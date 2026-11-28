# Generative Geometry — Pilot 4g Report

## Search Aligned With Permutation-Invariant Integration

### Executive result

Pilot 4g is a **positive but modest aligned-discovery result**, combined with a negative result for the stronger claim of a general descendant-value or lineage advantage at the primary endpoint.

At the pre-specified budget of 200 final-task training configurations, aligned sampled lookahead reduced mean log error from 0.481730 for invariant initial `dot` to 0.460007. The paired improvement was 0.021723, with 95% interval [0.001769, 0.041677]. The interval therefore satisfied the primary aligned-discovery criterion. Lookahead improved 14 of 20 replicate means; the exact two-sided sign-test probability was 0.115318, so the sign distribution alone was not decisive.

The main findings are:

- **Aligned search added value over the strong invariant baseline.** Lookahead beat invariant `dot` at every tested fitting budget, with positive intervals at all six budgets. Its mean budget-200 \(R^2\) was 0.617851, compared with 0.584498 for initial `dot`.
- **The specific primary descendant-value criterion failed.** Lookahead versus greedy gave 0.018874, with interval [-0.003010, 0.040759], despite extensive documented acceptance of non-improving children through descendant value.
- **No general lineage superiority was established at budget 200.** Independent search versus lookahead gave -0.014489, with interval [-0.032789, 0.003811]; the interval crosses zero. Lookahead nevertheless had the lower point-estimate mean error and won 15 of 20 replicate comparisons.
- **Feature-map alignment did not produce objective alignment.** Exact `abs(cross)` was encountered in 73 independent-search runs and 12 lookahead runs but selected in none. Its aligned development score was below the selected output's score in every one of those 85 runs.
- **A large supplied-area gap remained.** At budget 200, supplied area had mean log error 0.276470 and mean \(R^2=0.893062\). Lookahead trailed it by 0.183536 log-error units, with interval [0.167610, 0.199463] favoring supplied area.
- **Performance remained conditional.** Lookahead improved mean log error in three of four held-out families but not convex-radial configurations. Low-budget instability, non-monotonic sample efficiency, and ratio-expression failures remained visible.

The central conclusion is:

> Aligning constructor search with the downstream invariant representation can recover useful discovery beyond the initial constructor, but representation alignment is not sufficient for final-task alignment. Descendant evaluation remains mechanistically active without establishing a general lineage advantage, and constructor encounter remains distinct from development-score-based selection.

## Experimental design

The pre-run protocol was fixed before implementation or numerical results. Pilot 4g changed both development scoring and final searched-constructor integration to the same map:

\[
\Phi_{\mathrm{inv}}(E)=
\operatorname{sort}(\text{15 pairwise distances})
\;\Vert\;
\operatorname{sort}(\text{120 local-orbit constructor values}).
\]

For every valid candidate, the 135 resulting features were used in the same three development tasks, three internal family-held-out folds, and two development fitting budgets. The aligned score \(U_{\mathrm{inv}}\) was the median of 18 development \(R^2\) values clipped to \([-1,1]\). Final hull-area labels were excluded from search. Compactness remained acknowledged area-related guidance.

Three new searches were run from `dot`:

1. aligned greedy;
2. aligned sampled lookahead with five children and four grandchildren per valid child;
3. aligned independent sampling from the same depth-2 stochastic grammar used previously.

Every run received exactly 500 proposals, including duplicates, invalid candidates, children, and grandchildren. Every method archived the valid expression with highest aligned development score, including the root and encountered descendants. Search acceptance and output selection used no final hull-area labels or final test data.

The full design contained:

- 20 replicates and four leave-one-family-out folds;
- 80 runs per search condition and 240 search runs total;
- 120,000 proposal evaluations;
- five final representations;
- six nested final fitting budgets;
- 2,400 final model evaluations.

Searched and initial representations used 135 features. The matched supplied-area reference retained the Pilot 4f `fully_sorted` representation with 35 features. No new division prohibition, tail guard, variance bound, or stability intervention was introduced.

## Validation and reproduction

All computational checks passed:

- five expression parser round-trips;
- an aligned root-representation relabeling check with discrepancy zero;
- 28 required permutation-invariance checks;
- maximum required invariance discrepancy \(1.7763568394\times10^{-15}\);
- exactly 500 proposals in every search run;
- unique proposal and final-result keys;
- finite values for every valid aligned development score and every final metric;
- 960 reproduced Pilot 4f initial and supplied-area reference metrics;
- maximum absolute reproduction discrepancy \(4.44\times10^{-16}\);
- maximum scaled reproduction discrepancy \(2.45\times10^{-16}\).

The full run took 706.17 seconds. The two-replicate smoke test independently completed 12,000 proposals and 240 final evaluations before the full run. Smoke performance was not used to revise thresholds, search rules, or interpretation criteria.

## Primary result at budget 200

Lower log error is better. Paired differences are comparator log error minus focus log error, so positive differences favor the focus representation.

| Representation | Features | Mean \(R^2\) | Median \(R^2\) | 10th-percentile \(R^2\) | Minimum \(R^2\) | Mean log error |
|---|---:|---:|---:|---:|---:|---:|
| initial `dot` | 135 | 0.584498 | 0.632665 | 0.362250 | -0.044641 | 0.481730 |
| aligned greedy | 135 | 0.558785 | 0.654160 | 0.169281 | -0.905144 | 0.478881 |
| aligned sampled lookahead | 135 | **0.617851** | **0.701648** | 0.310161 | -0.968522 | **0.460007** |
| aligned independent search | 135 | 0.586147 | 0.654169 | 0.312177 | -0.458103 | 0.474496 |
| fully sorted supplied area | 35 | **0.893062** | **0.897769** | **0.848941** | **0.743647** | **0.276470** |

The primary comparison was:

\[
D=L_{\mathrm{initial}}-L_{\mathrm{lookahead}}
=0.021723,
\qquad 95\%\,\mathrm{CI}=[0.001769,0.041677].
\]

This satisfies the protocol's positive aligned-discovery rule, but the effect is small and its lower interval bound is close to zero. The 14-of-20 replicate win fraction and exact sign \(p=0.115318\) show that the interval result is driven by the magnitudes of paired improvements as well as their direction. It should not be summarized as an overwhelming or uniform advantage.

![Primary budget-200 comparisons](pilot4g_primary_comparisons.png)

## Secondary comparisons at budget 200

| Focus | Comparator | Difference | 95% interval | Focus replicate wins | Exact sign \(p\) |
|---|---|---:|---:|---:|---:|
| **sampled lookahead** | **initial** | **0.021723** | **[0.001769, 0.041677]** | **0.70** | **0.115318** |
| greedy | initial | 0.002849 | [-0.023815, 0.029512] | 0.65 | 0.263176 |
| independent search | initial | 0.007234 | [-0.013809, 0.028277] | 0.55 | 0.823803 |
| sampled lookahead | greedy | 0.018874 | [-0.003010, 0.040759] | 0.55 | 0.823803 |
| independent search | sampled lookahead | -0.014489 | [-0.032789, 0.003811] | 0.25 | 0.041389 |
| independent search | greedy | 0.004386 | [-0.025816, 0.034588] | 0.55 | 0.823803 |
| greedy | supplied area | -0.202411 | [-0.226523, -0.178299] | 0.00 | 0.000002 |
| sampled lookahead | supplied area | -0.183536 | [-0.199463, -0.167610] | 0.00 | 0.000002 |
| independent search | supplied area | -0.198025 | [-0.214795, -0.181255] | 0.00 | 0.000002 |
| supplied area | initial | 0.205259 | [0.193156, 0.217363] | 1.00 | 0.000002 |

Greedy and independent search did not establish improvements over invariant `dot` at the primary endpoint. Lookahead did, but neither greedy nor independent search was separated from lookahead by an interval excluding zero in every relevant primary comparison. In particular, independent search remains a matched competitive control, so the result is not evidence for unrestricted superiority of parent-chained development.

All three searched methods remained far below supplied area. This is not merely a failure to encounter the exact constructor: it also reflects which constructors the development objective retained.

Secondary comparisons are unadjusted for multiplicity and should be interpreted accordingly.

## Descendant value and lineage activity

Lookahead was highly active under the aligned development landscape:

| Condition | Runs | Accepted moves | Non-improving moves | Moves worse by \(10^{-4}\) | Descendant-value moves | Valid proposals | Exact-area runs encountered | Exact-area outputs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| greedy | 80 | 335 | 0 | 0 | 0 | 39,620 | 0 | 0 |
| sampled lookahead | 80 | **831** | **375** | **287** | **375** | 39,062 | 12 | 0 |
| independent search | 80 | 450 best-output updates | 0 | 0 | 0 | 38,550 | 73 | 0 |

Thus, 45.01% of accepted lookahead parent moves were non-improving under the immediate aligned score, and 34.54% were worse by more than \(10^{-4}\). These are direct demonstrations that the implemented descendant-value rule crossed immediate-score valleys. They are not, by themselves, evidence of a final-performance advantage.

The selected lookahead output was encountered:

- only as a grandchild in 45 runs;
- as both child and grandchild in 28 runs;
- only as a child in seven runs.

A grandchild therefore participated in the selected output's encounter history in 73 of 80 runs. This shows that descendant evaluation contributed to the output archive, but it does not identify descendant evaluation as the causal source of a significant budget-200 advantage over greedy or independent search.

At the primary endpoint, the specific descendant-value criterion required both a positive lookahead-versus-greedy interval and non-improving accepted children. The second condition was abundant; the first was not. **The specific primary descendant-value result is therefore negative.**

Secondary budgets were more favorable: lookahead-versus-greedy intervals were positive at budgets 25, 50, 500, and 1000, but crossed zero at 100 and 200. Descendant-value usefulness is consequently budget-dependent rather than uniform.

![Search activity and exact-area encounter](pilot4g_search_activity.png)

## Constructor encounter and output selection

Exact-area discovery exposes the remaining objective mismatch particularly clearly.

| Condition | Runs encountering valid `abs(cross)` | Valid area encounters | Mean best area score per run | Mean selected-output score | Minimum selected-minus-area score gap | Area selected |
|---|---:|---:|---:|---:|---:|---:|
| independent search | 73 | 278 | 0.039726 | 0.496536 | 0.063481 | 0 |
| sampled lookahead | 12 | 13 | 0.065537 | 0.659761 | 0.267166 | 0 |

In every run where exact area was encountered, another expression had a higher aligned robust development score and was selected instead. Yet supplied `abs(cross)` was decisively best on final hull area.

This separates two kinds of alignment:

1. **Feature-map alignment:** development and final learning see the same invariant constructor information.
2. **Objective alignment:** development usefulness ranks constructors according to their value for the final task.

Pilot 4g established the first by design. It did not establish the second. The robust development median spans perimeter, compactness, and hull vertex count, while final evaluation concerns hull area alone. A constructor can therefore be highly useful for final area without winning the multi-task development ranking. Encounter, parent retention, output selection, and final integration remain distinct stages.

All selected searched outputs had capped structural root distance two. Mean output depth was 1.9125 for greedy, 1.9250 for lookahead, and 1.8625 for independent search. Structural depth and accepted-move counts therefore do not explain the performance ranking by themselves.

## Held-out-family transfer at budget 200

Entries are mean log error; lower is better.

| Held-out family | Initial | Greedy | Lookahead | Independent | Supplied area |
|---|---:|---:|---:|---:|---:|
| convex radial | 0.551501 | 0.529246 | 0.564306 | 0.565711 | 0.329933 |
| interior points | 0.355987 | 0.348972 | 0.350380 | 0.365902 | 0.259566 |
| irregular radial | 0.456311 | 0.457475 | 0.432454 | 0.445057 | 0.301449 |
| elongated | 0.563119 | 0.579831 | 0.492888 | 0.521312 | 0.214934 |

Lookahead improved mean log error relative to initial `dot` on interior points, irregular radial, and elongated configurations. Its largest family-level gain was on elongated configurations: 0.070231 log-error units, with mean \(R^2\) increasing from 0.417912 to 0.560363. On convex-radial configurations, lookahead was worse by 0.012805 log-error units, and mean \(R^2\) decreased from 0.440547 to 0.386450.

Supplied area had the lowest mean log error in every family. No searched method eliminated the family-specific representation gap.

![Held-out-family transfer](pilot4g_family_transfer.png)

## Sample efficiency across budgets

Entries are mean log error; lower is better.

| Budget | Initial | Greedy | Lookahead | Independent | Supplied area |
|---:|---:|---:|---:|---:|---:|
| 25 | 0.702744 | 0.518215 | **0.452333** | 0.508342 | 0.486827 |
| 50 | 0.727152 | 0.495826 | **0.454935** | 0.482586 | 0.477435 |
| 100 | 0.648336 | 0.558045 | 0.545570 | 0.561456 | **0.322102** |
| 200 | 0.481730 | 0.478881 | **0.460007** | 0.474496 | **0.276470** |
| 500 | 0.436652 | 0.369086 | **0.337184** | 0.367395 | **0.258963** |
| 1000 | 0.425680 | 0.347359 | **0.315998** | 0.345521 | **0.253713** |

Lookahead-versus-initial improvements were positive at every budget:

| Budget | Difference | 95% interval | Lookahead replicate wins |
|---:|---:|---:|---:|
| 25 | 0.250410 | [0.199558, 0.301262] | 1.00 |
| 50 | 0.272216 | [0.239505, 0.304927] | 1.00 |
| 100 | 0.102766 | [0.073446, 0.132085] | 1.00 |
| 200 | 0.021723 | [0.001769, 0.041677] | 0.70 |
| 500 | 0.099468 | [0.083409, 0.115527] | 1.00 |
| 1000 | 0.109682 | [0.095749, 0.123615] | 1.00 |

At budgets 25 and 50, lookahead had lower point-estimate mean log error than supplied area, but their intervals crossed zero:

- budget 25: 0.034493 [-0.015283, 0.084270];
- budget 50: 0.022499 [-0.005310, 0.050309].

From budget 100 onward, supplied area was decisively better. The low-budget ordering therefore does not persist, and the curves are visibly non-monotonic for several high-dimensional representations. In particular, mean \(R^2\) for initial `dot` was -0.258174 at budget 25 and -0.300764 at budget 50 before becoming positive at larger budgets. These are small-sample integration effects, not evidence that additional data inherently harm the underlying constructor.

Lookahead also had positive intervals over independent search at budgets 25, 500, and 1000, while intervals crossed zero at 50, 100, and 200. The primary endpoint consequently supports competitive rather than universally superior lineage search.

![Sample efficiency](pilot4g_sample_efficiency.png)

## Heavy tails and retained failures

No numerical failures were hidden or removed. The experiment retained all selected expressions and all final metrics.

- Nine selected searched outputs contained division: four greedy and five independent-search outputs. None of the selected lookahead outputs contained division.
- The worst ratio-associated final result was greedy `sqrt_abs(divide(dot,u2))` on convex-radial configurations at budget 100, with \(R^2=-3.691564\).
- The worst final result overall was independent-search `add(w2,cross)` on elongated configurations at budget 25, with \(R^2=-5.239297\).
- At budget 200, the worst greedy result was the same ratio constructor, with \(R^2=-0.905144\).
- The worst budget-200 lookahead result was non-ratio `multiply(abs_diff(cross,dot),cross)` on convex-radial configurations, with \(R^2=-0.968522\).
- Supplied area's worst budget-200 result remained positive, with \(R^2=0.743647\).

The absence of a new stability guard is therefore visible in the results. Alignment did not eliminate low-budget failures, ratio instability, or negative held-out-family results. Pilot 4g does not test whether a ratio-specific guard would help; that remains a separate intervention.

## Interpretation for the generative programme

### 1. Integration and discovery are coupled, but not identical

Pilot 4f showed that invariant integration can unlock capability from fixed expressions. Pilot 4g shows that searching through that same integration layer can discover expressions with added value beyond invariant `dot`. The development readout is therefore not merely an external judge; it helps determine which effective capabilities search can find.

The modest primary effect nevertheless shows that fixing the integration interface does not solve discovery. The grammar, proposal distribution, development tasks, and output-selection rule continue to constrain the reachable and retained constructor set.

### 2. Descendant value is operational but not universally advantageous

Hundreds of accepted non-improving moves demonstrate real valley crossing, and grandchildren frequently supplied the archived output. However, the primary lookahead-versus-greedy interval crossed zero. The evidence supports a mechanism that can use descendant information, not a general claim that parent-chained lookahead is superior whenever it is active.

### 3. Objective misalignment can dominate constructor availability

Exact area was often encountered but never selected. This is a concrete generative gap: structure became reachable during search but was not made effectively available in the retained output because the development objective ranked other expressions higher. Invariant integration alone cannot close that gap.

### 4. Effective capability remains conditional

The ranking changed across fitting budgets and environment families. Lookahead was especially useful at very small budgets and on elongated configurations, while supplied area dominated from budget 100 onward and in every family at budget 200. These results support conditional claims about effective capability, not universal constructor or search rankings.

### 5. Discovery is not recovery of the supplied reference

Aligned search improved on its initial constructor without approaching the supplied-area reference at the primary endpoint. A system can therefore exhibit genuine developmental improvement while remaining far from a known task-specific constructor. Improvement, encounter, selection, integration, and reference-level performance must remain separate measurements.

## Limitations

- The experiment concerns a finite synthetic geometry grammar and one fixed ridge learner.
- The grammar, development tasks, gates, invariant integration map, and final target are researcher-supplied.
- Compactness is area-related development guidance; search was not free of indirect final-target information.
- The 120-value orbit expands each searched constructor block and is not claimed to be an optimal or permanent architecture.
- Proposal budgets are matched, not runtime, memory, or number of unique valid expressions.
- Independent and lineage methods intentionally have different proposal distributions.
- The primary interval is positive but narrow, and the exact sign test is not significant at 0.05.
- Secondary comparisons are unadjusted for multiplicity.
- No new ratio or stability intervention was tested.
- Positive results do not establish open-ended discovery, biological or cognitive relevance, optimal integration, or metaphysical conclusions.

A natural subsequent comparison would manipulate development-objective alignment or numerical stability one factor at a time. Neither was implemented or tested here.

## Reproducibility and file guide

### Core documents and implementation

- [Pre-run protocol](Pilot_4g_Protocol.md)
- [Self-contained implementation](generative_geometry_pilot4g.py)
- [Full-run log](pilot4g_full_run.log)
- [Smoke-run log](pilot4g_smoke_run.log)
- [Metadata and software versions](pilot4g_metadata.json)

### Raw and lineage outputs

- [Final raw results — 2,400 rows](pilot4g_raw_results.csv)
- [Complete proposal history — 120,000 rows](pilot4g_proposal_history.csv)
- [Accepted parent moves and best-output updates](pilot4g_accepted_moves.csv)
- [Search summaries — 240 runs](pilot4g_search_summary.csv)
- [Selected-constructor frequencies](pilot4g_constructor_summary.csv)
- [Required and diagnostic invariance checks](pilot4g_invariance_checks.csv)

### Derived results

- [Overall summaries](pilot4g_summary_overall.csv)
- [Family-level summaries](pilot4g_summary_by_family.csv)
- [All paired comparisons](pilot4g_paired_comparisons.csv)
- [Search-activity summary](pilot4g_search_activity_summary.csv)
- [Exact-area encounter and selection analysis](pilot4g_area_encounter_summary.csv)
- [Compact budget-200 review table](pilot4g_budget200_review.csv)

### Figures

- [Primary comparisons](pilot4g_primary_comparisons.png)
- [Sample efficiency](pilot4g_sample_efficiency.png)
- [Family transfer](pilot4g_family_transfer.png)
- [Search activity](pilot4g_search_activity.png)

The complete archive additionally retains the two-replicate smoke outputs, allowing the full and smoke analyses to be inspected separately.
