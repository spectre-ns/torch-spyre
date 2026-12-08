# Relayouts decided inside CP-SAT, not before allocation

Review direction on #7022 (2026-12-08): relayouts should not appear in the solver
interface, nothing about relayouts should be considered before allocation beyond the
edge itself, the oversized-copy check moves into CP-SAT, and the relayout price is an
expression over CP-SAT variables instead of a table pre-computed per division pair.

Decisions (user, 2026-12-08):
- CP-SAT only. The simulated-annealing co-optimizer and the `plan_solver` interface
  carry no relayouts (no `cd_parent_relayouts`, `chosen_relayouts`,
  `EdgeRelayoutCharge`).
- Per-pair correctness gates (movement_supported, projection on both frames, the
  #3926 transition bar, core-domain and gather rules, split range) are computed at
  CP-SAT model build and posted as clauses on the edge literal.
- The price is the exact fitted law written over the two ends' split symbols (bound
  to the CP-SAT split vars), lowered by the existing printer.

Status (2026-12-08): implemented as below on `implied-relayouts`, uncommitted. Item 3
landed as per-side tables, not a closed form; item 4 as `relayout_report()`.

## Shape

1. Allocator, before the solve: per read edge, only the division-independent gates
   (`solver_relayout_edge_context`, residency eligibility, carry writers, the
   lx_solver_relayout switches). Result: a `RelayoutEdge` (lx_relayout.py) holding
   the edge's ops, deps, frames and geometry. No views, no pairs, no prices, no
   spans. Handed to the CP-SAT solver only (`CpSatLayoutSolver.relayout_edges`),
   never on `CoreDivisionBuffer`. `_pricing_operations` reads the edge set.
2. CP-SAT model build (`_add_implied_relayouts`): for each edge whose two ends choose
   a division in this solve, `RelayoutEdge.menu(source, consumer)` evaluates the
   per-division views, the per-pair gates (legal pairs, as `RelayoutCandidate`s),
   each consumer division's destination span, and the price. A pair whose copy
   cannot fit in LX at all is never offered. Posts:
   - the derived literal (as today, in `constrain_residency`);
   - `_gate_divisions` on the legal pairs;
   - height = element over the consumer division of the destination span in units;
     `offset + height <= M` under the literal is the oversized check;
   - the price term, added to the objective next to `cost_expr`.
3. Price (`_relayout_menu`): `out_bytes * rate(g) / min(C_s, C_d)` with
   `rate(x) = (a + b log2 S_x) / (R_x dtype) + S_x / gbps` on the governing side g
   (smaller `(R, -S)`, source on a tie). Per side and division three integers: the
   scaled rate, the rank of `(R, -S)` among both sides', the scaled inverse core
   count. Each is an `implemented_function` of that side's split symbols, which
   `_print_AppliedUndef` tabulates over the buffer's divisions; the price is
   `coef * Piecewise((rate_s, rank_s <= rank_d), (rate_d, True)) * Max(inv_s,
   inv_d)`, gated by the edge literal (`printer.gated`). No table over pairs. A
   division whose split values another division of its side shares with different
   features is ambiguous; its pairs are dropped. A price that fails to lower pins
   its edge literal to 0 (warning).
4. Extraction: CP-SAT builds the `RelayoutCandidate` for each fired edge's chosen
   pair and returns `ChosenRelayout`s through the solver (`chosen_relayouts`
   property on the solver, not on buffers). Allocator realization reads that.
   `relayout_report()` gives every modelled edge (fired or not) with its price
   expression, value and offered pairs, for the cost dump.
5. Remove: `_cd_parent_relayouts`, `_drop_oversized_relayouts`, `_relayout_cost`,
   `cd_parent_relayouts`, `chosen_relayouts` (buffer field), `EdgeRelayoutCharge`,
   `edge_relayout_cost_term`, `relayouts_implied_by_plan` (CP-SAT asserts the same
   at extraction), SA relayout copies and moves, numpy / table-lowering support for
   the charge node, `RelayoutCandidate.group`.
6. Cost dump: relayout charges come from `CpSatLayoutSolver.off_expression_ns()`
   (`{"relayouts": ns}`), and `cost_expr_record(relayouts=solver.relayout_report())`
   fills `relayout_terms` and `priced_relayouts`. `score_ns` defaults to the
   expression's value plus the off-expression charges.

## Verification

- Price: `test_solver_relayout_implied` checks the menu price against
  `solver_relayout_pair_cost * executions` on every pair (both governing sides,
  unequal core domains), and that CP-SAT fires exactly when the spill exceeds it.
- Suites: test_solver_relayout_decision (CP-SAT only), _implied, _e2e (cpsat),
  test_sa_cooptimizer, test_cost_expr_dump, test_scratchpad_solver,
  test_coarse_tiling relayout tests, `make check-all-configs`.
