# Generative Geometry Reproduction Status

## Status date and baseline

Validated on 2026-11-29 against repository `main` at commit `b0367f7e98f9c69e8de70c759a32ffa0daef7dfd`, plus the recovered Pilot 4g, 4h, and 4i implementation files added with this status record.

This document records source recovery and execution validation. It does not replace any pilot's preregistered protocol or report, and it does not introduce new scientific claims.

## Recovered implementation coverage

Implementations are now available for Pilot 3, 3b, and Pilot 4 through 4i. Pilot 4g retains its previously recovered protocol, report, metadata, and run logs. The original Pilot 4h and 4i protocols, reports, and run metadata have not yet been recovered.

The historical `artifact_manifest.csv`, original raw archives, original generated figures, and complete-result archives remain unavailable. Generated smoke-test artifacts from this validation are intentionally not committed as though they were historical results.

## Execution validation

All listed implementations passed syntax and import checks. Two-replicate smoke tests were run for the Pilot 4 sequence, except Pilot 3b, which used three replicates. These tests establish executability and dependency consistency, not full numerical reproduction or statistical support for any experimental claim.

| Pilot | Replicates in validation | Raw final-result rows | Outcome |
|---|---:|---:|---|
| 3b | 3 | 1,944 | Passed |
| 4 | 2 | 864 | Passed |
| 4b | 2 | 240 | Passed |
| 4c | 2 | 384 | Passed |
| 4d | 2 | 768 across both arms | Passed |
| 4e | 2 | 480 | Passed |
| 4f | 2 | 1,680 | Passed using regenerated 4d/4e inputs |
| 4g | 2 | 240 | Passed using regenerated 4f inputs |
| 4h | 2 per stage | 1,344 across both stages | Passed using regenerated 4g inputs and fresh developmental replicates |
| 4i | 2 per stage | 3,072 across both stages | Passed using regenerated 4h inputs and fresh developmental replicates |

Pilot 4f's primary smoke estimate was 0.113793, matching its preserved historical smoke log. Pilot 4g produced 24 search runs, 12,000 proposal evaluations, and 240 final evaluations. Pilot 4h and 4i each generated 12,000 fresh proposal evaluations in addition to their exploratory-stage reproduction checks.

## Cross-stage reproduction checks

The regenerated dependent stages included internal comparisons against their immediate predecessors:

| Check | Rows or selections reproduced | Maximum discrepancy reported |
|---|---|---|
| 4f against 4e current-map results | 384 final rows | 3.55e-15 absolute |
| 4f against 4d ordered supplied-area reference | 48 final rows | 1.11e-16 absolute |
| 4g against 4f | 96 final rows | 2.22e-16 absolute |
| 4h against 4g development scores | 4,484 score rows | 1.11e-16 absolute |
| 4h against 4g terminal selections and final metrics | 24 selections and 240 final rows | 2.22e-16 absolute final-metric difference |
| 4i against 4h candidate scores | 4,270 score rows | 0 scaled difference |
| 4i against 4h selections and final metrics | 48 selections and 384 final rows | 4.44e-16 absolute final-metric difference |

All required representation-invariance checks passed: 28 in Pilot 4f, 28 in Pilot 4g, 28 in Pilot 4h, and 36 in Pilot 4i, including the eight multi-block checks introduced in 4i.

## Dependency and regeneration order

Pilots 4b, 4c, 4d, and 4e generate their own synthetic data. The later dependency chain is:

```text
4d ─┐
    ├─> 4f ─> 4g ─> 4h ─> 4i
4e ─┘
```

For a complete regenerated run, use each script's preregistered full replicate count and retain the sibling directory layout. Pilots 4f, 4g, and 4h expose input-directory arguments. Pilot 4i imports `generative_geometry_pilot4h` and reads the three confirmatory-fresh 4h CSV files from `../generative_geometry_pilot4h`; place the regenerated files there or stage the scripts and outputs in an equivalent sibling layout.

## Remaining reproduction work

- Run and independently audit a fresh full 20-replicate sequential regeneration.
- Preserve regenerated outputs separately from historical artifacts, with provenance and hashes.
- Recover the original Pilot 4h and 4i protocols, reports, and metadata if available.
- Recover the historical artifact manifest and original raw archives if available.
- Do not reinterpret smoke-test success as evidence of generative readiness, sustained constructive recursion, or universal architectural claims.
