# Generative Geometry — Pilot 4g Protocol

## Search Aligned With Invariant Integration

### Status

Protocol fixed on 2026-11-27 before implementation, smoke testing, or the full experiment. Numerical results must not be used to revise the hypotheses, search rules, proposal accounting, primary comparison, or interpretation criteria in this document.

## Research question

When constructor search and final learning use the same permutation-invariant integration representation, can aligned search discover constructors that outperform the strong invariant initial `dot` baseline?

The primary comparison is **aligned sampled lookahead versus invariant initial `dot`** at final fitting budget 200. Greedy and independent search are matched secondary conditions.

Pilot 4g isolates search–readout alignment. It introduces **no new ratio prohibition, tail guard, variance bound, or stability intervention** beyond the existing Pilot 4e gates.

## Alignment principle

For every candidate expression \(E\), the same integration map is used for development scoring and final learning:

\[
\Phi_{\mathrm{inv}}(E)=
\operatorname{sort}(\text{15 pairwise distances})
\;\Vert\;
\operatorname{sort}(\text{120 local-orbit constructor values}).
\]

The aligned development score is written \(U_{\mathrm{inv}}(E)\). Search accepts, rejects, and retains expressions using \(U_{\mathrm{inv}}\), not the non-invariant score used in Pilot 4e.

## Environment and data

The permuted environment is identical to Pilot 4e/4f:

- six normalized and randomly rotated points per configuration;
- independent point-label permutations within every configuration;
- four environment families;
- 1,200 training-pool and 800 test configurations per family and replicate;
- leave-one-family-out evaluation;
- 20 replicates and four folds;
- deterministic data, permutation, development, search, and final training-order seeds.

Development targets remain:

- hull perimeter;
- compactness;
- hull vertex count.

The held-out final target is convex-hull area. Hull-area labels are excluded from search and development scoring. Compactness remains acknowledged area-related guidance.

## Grammar and initial constructor

The grammar is unchanged:

- leaves `dot`, `cross`, `u2`, `v2`, `w2`;
- unary operations `abs`, `square`, `sqrt_abs`;
- binary operations `multiply`, `divide`, `add`, `abs_diff`;
- maximum expression depth 2;
- division \(a/(|b|+10^{-8})\).

Every search starts from `dot`. The exact-area reference is `abs(cross)`, which is not a direct mutation of `dot`.

## Invariant feature map

For each configuration:

1. compute and sort the 15 pairwise distances;
2. enumerate all 20 unordered point triples;
3. enumerate all six local vertex orderings of each triple;
4. evaluate the candidate on all 120 oriented local triples;
5. sort the 120 candidate values;
6. concatenate the two sorted blocks.

The resulting searched representation has 135 features. It is exactly invariant to arbitrary global point relabeling for every grammar expression. Orbit expansion is retained as the diagnostic integration foundation established in Pilot 4f, not claimed to be the optimal permanent representation.

The supplied-area reference uses the same-dimensional Pilot 4f `fully_sorted` representation: 15 sorted pairwise distances and 20 sorted `abs(cross)` values, for 35 features.

## Existing gates and aligned robust development score

Numerical validity, family near-constancy, small-sample near-constancy, and family scale-collapse gates are unchanged from Pilot 4e. Gates evaluate the original 20 anchored constructor values on development reference configurations. No additional stability or ratio rule is introduced.

For each final fold, three internal family-held-out development folds use fitting budgets 40 and 80 and 80 validation configurations. The learner is fixed ridge regression with training-only feature and target standardization.

For every candidate:

1. evaluate the original 20 values for the existing gates;
2. if valid, evaluate the 120 local-orbit values and sort them;
3. concatenate them with the sorted pairwise block;
4. fit the same development tasks, folds, and budgets through this 135-feature representation;
5. clip development \(R^2\) values to \([-1,1]\);
6. define \(U_{\mathrm{inv}}(E)\) as the median of the 18 task/fold/budget values.

The common initial `dot` score is computed once per run and is not charged against the proposal budget. Every subsequent proposed expression counts as one evaluation, including duplicates, gate failures, children, and grandchildren. A duplicate or gate failure consumes its slot without receiving a free cached development score.

## Best-output rule

Every method retains the valid expression with the highest aligned robust development score encountered, including the initial root. Exact score ties are resolved lexicographically. This archived expression is used for final evaluation. Output selection never uses hull-area labels or final test data.

## Fixed-budget aligned search conditions

Every search condition receives exactly 500 proposal evaluations per replicate/final-fold run. Search does not stop early. All methods use deterministic condition-specific seeds and the same development configurations within a run.

### 1. Aligned greedy

At each proposal:

1. sample one mutation uniformly from the current parent's neighborhood;
2. apply the existing gates and, if valid, compute \(U_{\mathrm{inv}}\);
3. replace the current parent only if
   \[
   U_{\mathrm{inv}}(E')>U_{\mathrm{inv}}(E_{\mathrm{current}})+10^{-4}.
   \]

### 2. Aligned sampled lookahead

The current parent begins at `dot`. Each round samples up to five distinct children without replacement from the current parent's neighborhood.

For each child:

1. evaluate the child, consuming one proposal;
2. if valid, sample four grandchildren uniformly with replacement and evaluate each;
3. define
   \[
   V_{\mathrm{inv}}(c)=\max\left(U_{\mathrm{inv}}(c),\max_{g\in G(c)}U_{\mathrm{inv}}(g)\right),
   \]
   with descendant penalty \(\lambda=0\);
4. update the best-output archive after every valid child or grandchild.

Select the valid child with highest sampled descendant value, resolving ties lexicographically. Replace the current parent with that child only if

\[
V_{\mathrm{inv}}(c)>U_{\mathrm{inv}}(E_{\mathrm{current}})+10^{-4}.
\]

The child becomes parent even when its immediate score does not improve, provided its descendant value passes this rule. A grandchild never directly replaces the child as parent. Invalid children receive no grandchildren. Final rounds are truncated at exactly 500 evaluations.

### 3. Aligned independent search

Each proposal is sampled independently from the same stochastic depth-2 expression generator used in Pilot 4e. There is no current parent. Valid expressions receive aligned development scores, and the best-output archive is updated.

## Search activity and lineage measures

The proposal history records condition, round, evaluation number, parent, expression, role, gates, aligned development scores, acceptance, and descendant values.

Search summaries include:

- terminal output expression and aligned score;
- accepted parent moves;
- non-improving moves and moves worse by more than \(10^{-4}\);
- lookahead moves accepted through descendant value;
- exact terminal and intermediate area discovery;
- capped minimum structural root distance.

Structural activity alone is not evidence of a performance advantage or causal scaffolding.

## Final representations and evaluation

Five final representations are evaluated:

- `initial`: invariant orbit-integrated `dot`;
- `greedy`: frozen output of aligned greedy;
- `sampled_lookahead`: frozen output of aligned lookahead;
- `independent_search`: frozen output of aligned independent search;
- `supplied_area`: Pilot 4f fully sorted `abs(cross)` reference.

Final searched and initial representations use 135 features. Supplied area uses 35 features.

Final evaluation uses:

- nested budgets 25, 50, 100, 200, 500, and 1000;
- fixed `Ridge(alpha=1e-3)`;
- training-only feature and target standardization;
- common training order across all representations within replicate/fold;
- MSE, NRMSE, \(R^2\), and \(\log(1+\mathrm{NRMSE})\).

The primary endpoint is budget 200. The full experiment contains 240 search runs, 120,000 proposals, and 2,400 final model evaluations.

## Pre-specified statistical comparisons

For each representation, compute \(L=\log(1+\mathrm{NRMSE})\) and average four test-family folds within each replicate. Comparisons use two-sided 95% Student-\(t\) intervals over 20 replicate differences.

For focus method \(M\) and comparator \(C\):

\[
D=L_C-L_M,
\]

so positive values favor the focus method.

### Primary

At budget 200:

- aligned sampled lookahead versus invariant initial `dot`.

A positive interval whose lower bound exceeds zero supports added value from the pre-specified aligned developmental search mechanism over the invariant initial constructor.

### Secondary

At budget 200:

- aligned greedy versus initial;
- aligned independent search versus initial;
- aligned sampled lookahead versus aligned greedy;
- aligned independent search versus aligned sampled lookahead;
- aligned independent search versus aligned greedy;
- aligned sampled lookahead versus supplied area;
- aligned greedy versus supplied area;
- aligned independent search versus supplied area;
- supplied area versus initial.

Other budgets, per-family results, medians, win fractions, exact sign tests, exact-area discovery, structural depth, and lineage activity are supporting analyses. Secondary comparisons are not adjusted for multiplicity.

## Interpretation rules fixed before testing

### Positive aligned-discovery result

Requires a positive primary lookahead-versus-initial interval. Improvements over the old non-invariant Pilot 4e results are not substitutes for outperforming the aligned initial baseline.

### Positive descendant-value result

Requires both:

- a positive aligned lookahead-versus-greedy interval; and
- documented accepted children whose immediate aligned score did not improve but whose sampled descendant value passed acceptance.

A positive primary result without these conditions is not a specific descendant-value advantage.

### No general lineage advantage

If independent search matches or outperforms lookahead, no general superiority of parent-chained development over direct sampling is claimed.

### Alignment is not a stability guard

The experiment does not test whether a new ratio prohibition or tail-stability rule improves search. Existing heavy tails and ratio failures must be preserved and reported.

### Supplied-area gap

Permuted fully sorted supplied area is the matched reference. Ordered supplied-area performance from earlier pilots remains descriptive background and is not a primary comparison.

## Limitations

- The grammar, development tasks, gates, integration map, and learner are researcher-supplied.
- The 120-value orbit expands the searched representation and is computationally heavier than the original 20-value block.
- Proposal count is matched, not runtime or memory.
- Independent and lineage methods have different proposal distributions by design.
- Frozen expressions are not used; this is new search under the aligned development landscape.
- Positive results would concern this finite synthetic setting and would not establish unrestricted open-endedness, optimal integration, or metaphysical conclusions.
