"""Generative Geometry Pilot 4i: multi-constructor retention and integration.

Pre-registered protocol: Pilot_4i_Protocol.md.
Six terminal retention rules act on identical candidate sets. Three-block sets
are evaluated with matched 135-feature and full 375-feature invariant maps.
No new search, ratio, variance, tail, or stability intervention is introduced.
"""

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn

SCRIPT_DIR = Path(__file__).resolve().parent
PILOT4H_DIR = SCRIPT_DIR.parent / "generative_geometry_pilot4h"
sys.path.insert(0, str(PILOT4H_DIR))
import generative_geometry_pilot4h as core

DEFAULT_REPLICATES = 20
STAGES = ["exploratory_4h", "confirmatory_fresh"]
EXPLORATORY_REPLICATE_START = 20
FRESH_REPLICATE_START = 40
FAMILIES = core.FAMILIES
SEARCH_CONDITIONS = core.SEARCH_CONDITIONS
BUDGETS = core.BUDGETS
PROPOSAL_BUDGET = core.PROPOSAL_BUDGET
PRIMARY_BUDGET = 200
SCORE_COLUMNS = core.SCORE_COLUMNS
AREA_EXPRESSION = core.AREA_EXPRESSION
INITIAL_EXPRESSION = core.INITIAL_EXPRESSION
SINGLE_RULES = ["single_multi", "single_compactness"]
THREE_RULES = ["top3_multi", "task_diverse3", "random3", "area_forced3"]
RETENTION_RULES = SINGLE_RULES + THREE_RULES
TASK_SCORE_COLUMNS = {
    "multi_task": "development_robust_r2",
    "compactness": "compactness_robust_r2",
    "perimeter": "perimeter_robust_r2",
    "hull_count": "hull_count_robust_r2",
}
MATCHED_INDICES = np.rint(np.linspace(0, 119, 40)).astype(int)
if len(MATCHED_INDICES) != 40 or len(np.unique(MATCHED_INDICES)) != 40:
    raise RuntimeError("Capacity-matched order-statistic indices are not unique")


def representation_name(condition, rule, mode=None):
    if rule in SINGLE_RULES:
        return f"{condition}__{rule}"
    return f"{condition}__{rule}__{mode}"


def stable_random_seed(stage, condition, replicate, test_family):
    text = f"pilot4i|{stage}|{condition}|{replicate}|{test_family}|random3"
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="big", signed=False)


def ranked_records(group, score_column):
    return sorted(
        group.to_dict("records"),
        key=lambda row: (-float(row[score_column]), row["expression"]),
    )


def select_retention_sets(candidate_rows):
    """Apply all six rules to exactly the same frozen candidate sets."""
    frame = pd.DataFrame(candidate_rows)
    keys = ["stage", "condition", "replicate", "test_family"]
    selected_rows = []
    for key_values, group in frame.groupby(keys, sort=True):
        key = dict(zip(keys, key_values))
        if len(group) < 3:
            raise RuntimeError(f"Fewer than three candidates for {key}")
        area_encountered = bool((group.expression == AREA_EXPRESSION).any())
        rankings = {
            task: ranked_records(group, column)
            for task, column in TASK_SCORE_COLUMNS.items()
        }
        rule_expressions = {
            "single_multi": [rankings["multi_task"][0]["expression"]],
            "single_compactness": [rankings["compactness"][0]["expression"]],
            "top3_multi": [row["expression"] for row in rankings["multi_task"][:3]],
        }
        diverse = []
        for task in ["compactness", "perimeter", "hull_count"]:
            chosen = next(
                row["expression"] for row in rankings[task]
                if row["expression"] not in diverse
            )
            diverse.append(chosen)
        rule_expressions["task_diverse3"] = diverse
        random_seed = stable_random_seed(
            key["stage"], key["condition"], key["replicate"], key["test_family"]
        )
        lexical = sorted(group.expression.tolist())
        rng = np.random.default_rng(random_seed)
        random_indices = rng.choice(len(lexical), size=3, replace=False)
        rule_expressions["random3"] = [lexical[index] for index in random_indices]
        if area_encountered:
            area_set = [AREA_EXPRESSION]
            area_set.extend(
                row["expression"] for row in rankings["multi_task"]
                if row["expression"] != AREA_EXPRESSION
            )
            rule_expressions["area_forced3"] = area_set[:3]
        else:
            rule_expressions["area_forced3"] = list(rule_expressions["top3_multi"])

        by_expression = {row["expression"]: row for row in group.to_dict("records")}
        for rule in RETENTION_RULES:
            expressions = sorted(rule_expressions[rule])
            expected = 1 if rule in SINGLE_RULES else 3
            if len(expressions) != expected or len(set(expressions)) != expected:
                raise RuntimeError(f"Retention cardinality failure for {key}, {rule}")
            records = [by_expression[expression] for expression in expressions]
            score_payload = {
                expression: {column: float(by_expression[expression][column]) for column in SCORE_COLUMNS}
                for expression in expressions
            }
            selected_rows.append({
                **key,
                "retention_rule": rule,
                "expression_set": "|".join(expressions),
                "set_cardinality": expected,
                "expression_depths": "|".join(
                    str(core.expression_depth(core.parse_expression(expression)))
                    for expression in expressions
                ),
                "candidate_count": int(len(group)),
                "area_encountered": area_encountered,
                "area_retained": AREA_EXPRESSION in expressions,
                "area_forced": bool(rule == "area_forced3" and area_encountered),
                "division_count": int(sum("divide(" in expression for expression in expressions)),
                "candidate_evaluations": PROPOSAL_BUDGET,
                "random_seed": random_seed if rule == "random3" else 0,
                "mean_selected_multi_task": float(np.mean([
                    record["development_robust_r2"] for record in records
                ])),
                "minimum_selected_multi_task": float(np.min([
                    record["development_robust_r2"] for record in records
                ])),
                "mean_selected_compactness": float(np.mean([
                    record["compactness_robust_r2"] for record in records
                ])),
                "selected_score_json": json.dumps(score_payload, sort_keys=True),
            })
    return selected_rows


def base_features_for_fold(datasets, train_families, test_family):
    base_train = np.sort(np.vstack([
        datasets[family]["pairwise"][:core.TRAIN_POOL_PER_FAMILY]
        for family in train_families
    ]), axis=1)
    base_test = np.sort(
        datasets[test_family]["pairwise"][core.TRAIN_POOL_PER_FAMILY:], axis=1
    )
    return base_train, base_test


def expression_block_for_fold(datasets, train_families, test_family, expression):
    tree = core.parse_expression(expression)

    def block(family, train):
        values = datasets[family]["orbit_leaves"]
        values = values[:core.TRAIN_POOL_PER_FAMILY] if train else values[core.TRAIN_POOL_PER_FAMILY:]
        return np.sort(core.evaluate_expression(values, tree), axis=1)

    train_block = np.concatenate([block(family, True) for family in train_families], axis=0)
    test_block = block(test_family, False)
    if train_block.shape[1] != 120 or test_block.shape[1] != 120:
        raise RuntimeError("Unexpected local-orbit block width")
    return train_block, test_block


def combine_blocks(base_train, base_test, blocks, mode):
    if mode == "single135":
        if len(blocks) != 1:
            raise RuntimeError("Single integration requires one block")
        selected = blocks
    elif mode == "matched135":
        if len(blocks) != 3:
            raise RuntimeError("Matched integration requires three blocks")
        selected = [(train[:, MATCHED_INDICES], test[:, MATCHED_INDICES]) for train, test in blocks]
    elif mode == "full375":
        if len(blocks) != 3:
            raise RuntimeError("Full integration requires three blocks")
        selected = blocks
    else:
        raise RuntimeError(f"Unknown integration mode: {mode}")
    x_train = np.column_stack([base_train] + [block[0] for block in selected])
    x_test = np.column_stack([base_test] + [block[1] for block in selected])
    return x_train, x_test


def final_rows_for_fold(datasets, selections, stage, replicate, test_family):
    train_families = [family for family in FAMILIES if family != test_family]
    final_index = core.TARGETS.index(core.FINAL_TARGET)
    y_train_full = np.concatenate([
        datasets[family]["targets"][:core.TRAIN_POOL_PER_FAMILY, final_index]
        for family in train_families
    ])
    y_test = datasets[test_family]["targets"][core.TRAIN_POOL_PER_FAMILY:, final_index]
    order_seed = 80_000_000 + replicate * 2069 + FAMILIES.index(test_family) * 100_003
    order = np.random.default_rng(order_seed).permutation(len(y_train_full))
    base_train, base_test = base_features_for_fold(datasets, train_families, test_family)
    block_cache = {}

    def cached_block(expression):
        if expression not in block_cache:
            block_cache[expression] = expression_block_for_fold(
                datasets, train_families, test_family, expression
            )
        return block_cache[expression]

    evaluation_items = []
    for selected in selections:
        expressions = selected["expression_set"].split("|")
        modes = ["single135"] if selected["retention_rule"] in SINGLE_RULES else ["matched135", "full375"]
        for mode in modes:
            evaluation_items.append({
                "search_condition": selected["condition"],
                "retention_rule": selected["retention_rule"],
                "representation": representation_name(
                    selected["condition"], selected["retention_rule"], mode
                ),
                "expression_set": selected["expression_set"],
                "expressions": expressions,
                "candidate_evaluations": PROPOSAL_BUDGET,
                "mode": mode,
                "set_cardinality": selected["set_cardinality"],
                "area_encountered": selected["area_encountered"],
                "area_retained": selected["area_retained"],
                "supplied": False,
            })
    evaluation_items.extend([
        {
            "search_condition": "reference", "retention_rule": "initial",
            "representation": "reference__initial", "expression_set": INITIAL_EXPRESSION,
            "expressions": [INITIAL_EXPRESSION], "candidate_evaluations": 0,
            "mode": "single135", "set_cardinality": 1, "area_encountered": False,
            "area_retained": False, "supplied": False,
        },
        {
            "search_condition": "reference", "retention_rule": "supplied_area",
            "representation": "reference__supplied_area", "expression_set": AREA_EXPRESSION,
            "expressions": [AREA_EXPRESSION], "candidate_evaluations": 0,
            "mode": "supplied35", "set_cardinality": 1, "area_encountered": False,
            "area_retained": True, "supplied": True,
        },
    ])

    rows = []
    for item in evaluation_items:
        if item["supplied"]:
            x_train_full, x_test, pairwise_mode, constructor_mode = core.invariant_representation_for_fold(
                datasets, train_families, test_family, core.AREA_TREE, supplied=True
            )
            aggregation = "fully_sorted"
        else:
            blocks = [cached_block(expression) for expression in item["expressions"]]
            x_train_full, x_test = combine_blocks(
                base_train, base_test, blocks, item["mode"]
            )
            pairwise_mode = "sorted15"
            constructor_mode = item["mode"]
            aggregation = "orbit_order_statistics" if item["mode"] == "matched135" else "fully_orbit_sorted"
        for budget in BUDGETS:
            chosen = order[:budget]
            metrics = core.fit_and_evaluate(
                x_train_full[chosen], y_train_full[chosen], x_test, y_test
            )
            rows.append({
                "stage": stage,
                "environment": "permuted",
                "replicate": replicate,
                "test_family": test_family,
                "search_condition": item["search_condition"],
                "selector": item["retention_rule"],
                "retention_rule": item["retention_rule"],
                "representation": item["representation"],
                "expression": item["expression_set"],
                "expression_set": item["expression_set"],
                "candidate_evaluations": item["candidate_evaluations"],
                "aggregation": aggregation,
                "pairwise_mode": pairwise_mode,
                "constructor_mode": constructor_mode,
                "integration_mode": item["mode"],
                "set_cardinality": item["set_cardinality"],
                "area_encountered": bool(item["area_encountered"]),
                "area_retained": bool(item["area_retained"]),
                "budget": budget,
                "n_features": x_train_full.shape[1],
                "train_order_seed": order_seed,
                **metrics,
            })
    return rows


def run_stage(stage, replicates, frozen_candidates=None):
    candidate_rows, selected_rows, result_rows = [], [], []
    fresh_proposals, fresh_search = [], []
    if stage == "exploratory_4h":
        replicate_values = range(
            EXPLORATORY_REPLICATE_START, EXPLORATORY_REPLICATE_START + replicates
        )
    else:
        replicate_values = range(FRESH_REPLICATE_START, FRESH_REPLICATE_START + replicates)

    for replicate in replicate_values:
        ordered = core.build_ordered_datasets(replicate)
        datasets = core.build_permuted_datasets(ordered, replicate)
        for fold, test_family in enumerate(FAMILIES):
            train_families = [family for family in FAMILIES if family != test_family]
            if stage == "exploratory_4h":
                fold_frame = frozen_candidates[
                    (frozen_candidates.replicate == replicate)
                    & (frozen_candidates.test_family == test_family)
                ].copy()
                if len(fold_frame) == 0 or set(fold_frame.condition) != set(SEARCH_CONDITIONS):
                    raise RuntimeError("Incomplete frozen Pilot 4h candidates")
                fold_candidates = fold_frame.to_dict("records")
            else:
                context = core.make_search_context(
                    datasets, train_families,
                    90_000_000 + replicate * 3001 + fold * 100_003,
                )
                score_cache = {}
                root_result = core.score_search_proposal(core.INITIAL_TREE, context)
                if not root_result["valid"]:
                    raise RuntimeError("Initial root failed existing gates")
                fold_candidates = []
                for condition_index, condition in enumerate(SEARCH_CONDITIONS):
                    _, _, records, summary = core.run_search_condition(
                        condition, context, replicate, test_family,
                        94_000_000 + replicate * 4001 + fold * 100_003 + condition_index * 1009,
                    )
                    if len(records) != PROPOSAL_BUDGET:
                        raise RuntimeError("Fresh proposal budget mismatch")
                    summary.update({
                        "stage": stage, "replicate": replicate, "test_family": test_family
                    })
                    fresh_search.append(summary)
                    for record in records:
                        record["stage"] = stage
                    fresh_proposals.extend(records)
                    fold_candidates.extend(core.candidate_rows_from_records(
                        records, context, stage, condition, replicate, test_family,
                        root_result["scores"], score_cache, np.nan,
                    ))
            fold_selections = select_retention_sets(fold_candidates)
            candidate_rows.extend(fold_candidates)
            selected_rows.extend(fold_selections)
            result_rows.extend(final_rows_for_fold(
                datasets, fold_selections, stage, replicate, test_family
            ))
        print(f"{stage}: completed replicate {replicate}", flush=True)
    return {
        "candidates": pd.DataFrame(candidate_rows),
        "selections": pd.DataFrame(selected_rows),
        "raw": pd.DataFrame(result_rows),
        "fresh_proposals": pd.DataFrame(fresh_proposals),
        "fresh_search": pd.DataFrame(fresh_search),
    }


def validate_multi_block_invariance():
    rows = []
    expressions = [INITIAL_EXPRESSION, "abs_diff(u2,v2)", AREA_EXPRESSION]
    for family_index, family in enumerate(FAMILIES):
        raw, targets = core.make_family_dataset(family, 0)
        first = core.dataset_dictionary(raw, targets)
        second = core.dataset_dictionary(
            core.permute_raw(raw, 97_000_000 + family_index * 100_003), targets
        )
        first_base = np.sort(first["pairwise"], axis=1)
        second_base = np.sort(second["pairwise"], axis=1)
        first_blocks, second_blocks = [], []
        for expression in expressions:
            tree = core.parse_expression(expression)
            first_blocks.append(np.sort(
                core.evaluate_expression(first["orbit_leaves"], tree), axis=1
            ))
            second_blocks.append(np.sort(
                core.evaluate_expression(second["orbit_leaves"], tree), axis=1
            ))
        for mode in ["matched135", "full375"]:
            first_x, _ = combine_blocks(
                first_base, first_base, list(zip(first_blocks, first_blocks)), mode
            )
            second_x, _ = combine_blocks(
                second_base, second_base, list(zip(second_blocks, second_blocks)), mode
            )
            difference = float(np.max(np.abs(first_x - second_x)))
            rows.append({
                "family": family,
                "check": f"multi_block_{mode}",
                "expression": "|".join(expressions),
                "required_invariant": True,
                "max_absolute_difference": difference,
                "tolerance": core.INVARIANCE_TOLERANCE,
                "passes": bool(difference <= core.INVARIANCE_TOLERANCE),
                "values_compared": int(first_x.size),
            })
    return pd.DataFrame(rows)


def validate_stage_a_reproduction(result, pilot4h_dir):
    candidates = result["candidates"]
    selections = result["selections"]
    raw = result["raw"]
    previous_candidates = pd.read_csv(
        pilot4h_dir / "pilot4h_confirmatory_fresh_candidate_scores.csv"
    )
    previous_selections = pd.read_csv(
        pilot4h_dir / "pilot4h_confirmatory_fresh_selections.csv"
    )
    previous_raw = pd.read_csv(pilot4h_dir / "pilot4h_confirmatory_fresh_raw_results.csv")
    replicates = int(raw.replicate.nunique())
    previous_candidates = previous_candidates[previous_candidates.replicate < 20 + replicates]
    previous_selections = previous_selections[previous_selections.replicate < 20 + replicates]
    previous_raw = previous_raw[previous_raw.replicate < 20 + replicates]

    candidate_keys = ["condition", "replicate", "test_family", "expression"]
    candidate_merge = candidates.merge(
        previous_candidates,
        on=candidate_keys, suffixes=("_4i", "_4h"), validate="one_to_one",
    )
    if len(candidate_merge) != len(candidates) or len(candidate_merge) != len(previous_candidates):
        raise RuntimeError("Incomplete Pilot 4h candidate reproduction join")
    candidate_max_scaled = 0.0
    for column in SCORE_COLUMNS:
        difference = np.abs(candidate_merge[f"{column}_4i"] - candidate_merge[f"{column}_4h"])
        scaled = difference / np.maximum(1.0, np.abs(candidate_merge[f"{column}_4h"]))
        candidate_max_scaled = max(candidate_max_scaled, float(scaled.max()))
    if candidate_max_scaled > 1e-10:
        raise RuntimeError("Frozen Pilot 4h candidate scores changed")

    current = selections[selections.retention_rule.isin(SINGLE_RULES)].copy()
    current["previous_selector"] = current.retention_rule.map({
        "single_multi": "multi_task", "single_compactness": "compactness"
    })
    previous_selections = previous_selections[
        previous_selections.selector.isin(["multi_task", "compactness"])
    ]
    selection_merge = current.merge(
        previous_selections,
        left_on=["condition", "replicate", "test_family", "previous_selector"],
        right_on=["condition", "replicate", "test_family", "selector"],
        suffixes=("_4i", "_4h"), validate="one_to_one",
    )
    expected_selections = replicates * len(FAMILIES) * len(SEARCH_CONDITIONS) * 2
    if len(selection_merge) != expected_selections:
        raise RuntimeError("Incomplete Pilot 4h selected-expression reproduction join")
    if not (selection_merge.expression_set == selection_merge.expression).all():
        raise RuntimeError("Single-constructor rules did not recover Pilot 4h outputs")

    current_raw = raw[
        raw.retention_rule.isin(SINGLE_RULES + ["initial", "supplied_area"])
    ].copy()

    def previous_representation(row):
        if row["retention_rule"] == "single_multi":
            return f"{row['search_condition']}__multi_task"
        if row["retention_rule"] == "single_compactness":
            return f"{row['search_condition']}__compactness"
        return row["representation"]

    current_raw["previous_representation"] = current_raw.apply(previous_representation, axis=1)
    raw_merge = current_raw.merge(
        previous_raw,
        left_on=["replicate", "test_family", "budget", "previous_representation"],
        right_on=["replicate", "test_family", "budget", "representation"],
        suffixes=("_4i", "_4h"), validate="one_to_one",
    )
    expected_raw = replicates * len(FAMILIES) * 8 * len(BUDGETS)
    if len(raw_merge) != expected_raw:
        raise RuntimeError("Incomplete Pilot 4h final-metric reproduction join")
    if not (raw_merge.expression_4i == raw_merge.expression_4h).all():
        raise RuntimeError("Pilot 4h reproduction expression mismatch")
    maximum_absolute = 0.0
    maximum_scaled = 0.0
    for metric in ["mse", "nrmse", "r2", "log1p_nrmse"]:
        difference = np.abs(raw_merge[f"{metric}_4i"] - raw_merge[f"{metric}_4h"])
        maximum_absolute = max(maximum_absolute, float(difference.max()))
        scaled = difference / np.maximum(1.0, np.abs(raw_merge[f"{metric}_4h"]))
        maximum_scaled = max(maximum_scaled, float(scaled.max()))
    if maximum_scaled > 1e-10:
        raise RuntimeError(f"Pilot 4h final reproduction failed: {maximum_scaled}")
    return {
        "candidate_score_rows_compared": int(len(candidate_merge)),
        "candidate_score_max_scaled_difference": candidate_max_scaled,
        "single_selected_expressions_reproduced": int(len(selection_merge)),
        "final_rows_reproduced": int(len(raw_merge)),
        "final_max_absolute_metric_difference": maximum_absolute,
        "final_max_scaled_metric_difference": maximum_scaled,
    }


def mechanism_comparisons(raw):
    rows = []
    for stage in STAGES:
        for budget in BUDGETS:
            for condition in SEARCH_CONDITIONS:
                single = representation_name(condition, "single_multi")
                compact = representation_name(condition, "single_compactness")
                top_matched = representation_name(condition, "top3_multi", "matched135")
                top_full = representation_name(condition, "top3_multi", "full375")
                task_matched = representation_name(condition, "task_diverse3", "matched135")
                task_full = representation_name(condition, "task_diverse3", "full375")
                random_matched = representation_name(condition, "random3", "matched135")
                random_full = representation_name(condition, "random3", "full375")
                comparisons = [
                    (top_matched, single),
                    (top_full, single),
                    (task_matched, top_matched),
                    (task_full, top_full),
                    (top_matched, random_matched),
                    (top_full, random_full),
                    (compact, single),
                    (top_matched, "reference__initial"),
                    (top_matched, "reference__supplied_area"),
                    (top_full, "reference__initial"),
                    (top_full, "reference__supplied_area"),
                ]
                for rule in THREE_RULES:
                    comparisons.append((
                        representation_name(condition, rule, "full375"),
                        representation_name(condition, rule, "matched135"),
                    ))
                for focus, comparator in comparisons:
                    primary = bool(
                        stage == "confirmatory_fresh" and budget == PRIMARY_BUDGET
                        and condition == "sampled_lookahead"
                        and focus == top_matched and comparator == single
                    )
                    rows.append(core.one_comparison(
                        raw, stage, focus, comparator, budget, primary=primary
                    ))
    return pd.DataFrame(rows)


def area_interval_statistics(differences):
    differences = np.asarray(differences, dtype=float)
    if len(differences) >= 2:
        return core.interval_statistics(differences)
    nonzero = differences[differences != 0]
    positives = int(np.sum(nonzero > 0))
    p_value = float(core.binomtest(positives, len(nonzero), 0.5).pvalue) if len(nonzero) else 1.0
    return {
        "replicates": int(len(differences)),
        "mean_log_error_difference": float(differences.mean()) if len(differences) else np.nan,
        "ci95_low": np.nan,
        "ci95_high": np.nan,
        "ci_excludes_zero": False,
        "positive_favors_focus": True,
        "replicate_win_fraction": float(np.mean(differences > 0)) if len(differences) else np.nan,
        "exact_sign_p": p_value,
    }


def area_forced_comparisons(raw):
    rows = []
    for stage in STAGES:
        for budget in BUDGETS:
            for condition in SEARCH_CONDITIONS:
                for mode in ["matched135", "full375"]:
                    focus = representation_name(condition, "area_forced3", mode)
                    comparator = representation_name(condition, "top3_multi", mode)
                    subset = raw[
                        (raw.stage == stage) & (raw.budget == budget)
                        & raw.representation.isin([focus, comparator])
                    ]
                    wide = subset.pivot(
                        index=["replicate", "test_family"], columns="representation",
                        values="log1p_nrmse",
                    )
                    flags = subset[subset.representation == focus].set_index(
                        ["replicate", "test_family"]
                    ).area_encountered
                    wide = wide[wide.index.isin(flags[flags].index)]
                    differences = (wide[comparator] - wide[focus]).groupby("replicate").mean()
                    result = {
                        "stage": stage, "budget": budget, "condition": condition,
                        "integration_mode": mode, "focus_representation": focus,
                        "comparator_representation": comparator,
                        "eligible_runs": int(len(wide)),
                        "focus_mean_log1p_nrmse": float(wide[focus].mean()),
                        "comparator_mean_log1p_nrmse": float(wide[comparator].mean()),
                    }
                    result.update(area_interval_statistics(differences.to_numpy()))
                    rows.append(result)
    return pd.DataFrame(rows)


def selection_summaries(selections):
    activity = selections.groupby(
        ["stage", "condition", "retention_rule"], sort=True
    ).agg(
        runs=("expression_set", "size"),
        mean_candidate_count=("candidate_count", "mean"),
        area_encountered_runs=("area_encountered", "sum"),
        area_retained_runs=("area_retained", "sum"),
        area_forced_runs=("area_forced", "sum"),
        mean_division_count=("division_count", "mean"),
        sets_with_division=("division_count", lambda values: int(np.sum(values > 0))),
        mean_selected_multi_task=("mean_selected_multi_task", "mean"),
        mean_minimum_selected_multi_task=("minimum_selected_multi_task", "mean"),
        unique_sets=("expression_set", "nunique"),
    ).reset_index()

    keys = ["stage", "condition", "replicate", "test_family"]
    pivot = selections.pivot(
        index=keys, columns="retention_rule", values="expression_set"
    ).reset_index()
    overlaps = []
    for (stage, condition), group in pivot.groupby(["stage", "condition"]):
        for first_index, first in enumerate(RETENTION_RULES):
            for second in RETENTION_RULES[first_index + 1:]:
                jaccards = []
                for first_set, second_set in zip(group[first], group[second]):
                    a = set(first_set.split("|"))
                    b = set(second_set.split("|"))
                    jaccards.append(len(a & b) / len(a | b))
                overlaps.append({
                    "stage": stage, "condition": condition,
                    "rule_a": first, "rule_b": second, "runs": len(group),
                    "exact_set_agreement_fraction": float((group[first] == group[second]).mean()),
                    "mean_jaccard_overlap": float(np.mean(jaccards)),
                })
    return activity, pd.DataFrame(overlaps)


def validate_outputs(candidates, selections, raw, fresh_proposals, fresh_search, replicates):
    expected_raw = 2 * replicates * len(FAMILIES) * 32 * len(BUDGETS)
    expected_selections = (
        2 * replicates * len(FAMILIES) * len(SEARCH_CONDITIONS) * len(RETENTION_RULES)
    )
    expected_fresh = (
        replicates * len(FAMILIES) * len(SEARCH_CONDITIONS) * PROPOSAL_BUDGET
    )
    if len(raw) != expected_raw or len(selections) != expected_selections:
        raise RuntimeError(f"Unexpected result counts: raw={len(raw)}, selections={len(selections)}")
    if len(fresh_proposals) != expected_fresh or len(fresh_search) != replicates * len(FAMILIES) * 3:
        raise RuntimeError("Unexpected fresh search output counts")
    candidate_keys = ["stage", "condition", "replicate", "test_family", "expression"]
    selection_keys = ["stage", "condition", "replicate", "test_family", "retention_rule"]
    raw_keys = ["stage", "replicate", "test_family", "representation", "budget"]
    if candidates.duplicated(candidate_keys).any() or selections.duplicated(selection_keys).any():
        raise RuntimeError("Duplicate candidate or selected-set key")
    if raw.duplicated(raw_keys).any():
        raise RuntimeError("Duplicate final result key")
    if not np.isfinite(candidates[SCORE_COLUMNS].to_numpy()).all():
        raise RuntimeError("Non-finite candidate development score")
    if not np.isfinite(raw[["mse", "nrmse", "r2", "log1p_nrmse"]].to_numpy()).all():
        raise RuntimeError("Non-finite final metric")
    counts = fresh_proposals.groupby(["condition", "replicate", "test_family"]).size()
    if not (counts == PROPOSAL_BUDGET).all():
        raise RuntimeError("Fresh search did not consume exactly 500 proposals")
    candidate_counts = selections.groupby(
        ["stage", "condition", "replicate", "test_family"]
    ).candidate_count.nunique()
    if not (candidate_counts == 1).all():
        raise RuntimeError("Retention rules did not receive identical candidate sets")
    cardinalities = selections.groupby("retention_rule").set_cardinality.unique()
    for rule in SINGLE_RULES:
        if list(cardinalities[rule]) != [1]:
            raise RuntimeError("Single-rule cardinality mismatch")
    for rule in THREE_RULES:
        if list(cardinalities[rule]) != [3]:
            raise RuntimeError("Three-rule cardinality mismatch")
    matched = raw[raw.integration_mode == "matched135"]
    full = raw[raw.integration_mode == "full375"]
    singles = raw[raw.integration_mode == "single135"]
    if not (matched.n_features == 135).all() or not (full.n_features == 375).all():
        raise RuntimeError("Three-block feature-count mismatch")
    if not (singles.n_features == 135).all():
        raise RuntimeError("Single-block feature-count mismatch")
    if not (raw[raw.integration_mode == "supplied35"].n_features == 35).all():
        raise RuntimeError("Supplied-area feature count changed")
    fresh_current = selections[
        (selections.stage == "confirmatory_fresh")
        & (selections.retention_rule == "single_multi")
    ]
    merged = fresh_current.merge(
        fresh_search[["condition", "replicate", "test_family", "output_expression"]],
        on=["condition", "replicate", "test_family"], validate="one_to_one",
    )
    if not (merged.expression_set == merged.output_expression).all():
        raise RuntimeError("Fresh single-multi output differs from aligned search archive")
    area_absent = selections[~selections.area_encountered]
    top = area_absent[area_absent.retention_rule == "top3_multi"].set_index(selection_keys[:-1])
    forced = area_absent[area_absent.retention_rule == "area_forced3"].set_index(selection_keys[:-1])
    if not top.expression_set.equals(forced.expression_set):
        raise RuntimeError("Forced-area rule differs from top-three when area is absent")


def save_figures(raw, comparisons, area_comparisons, output_dir):
    stage = "confirmatory_fresh"
    selected = comparisons[
        (comparisons.stage == stage) & (comparisons.budget == PRIMARY_BUDGET)
        & (
            comparisons.focus_representation.str.contains("top3_multi|task_diverse3")
            | comparisons.comparator_representation.str.contains("random3")
        )
    ].copy()
    fig, axes = plt.subplots(1, 3, figsize=(18, 10), sharex=True)
    for ax, condition in zip(axes, SEARCH_CONDITIONS):
        group = selected[
            selected.focus_representation.str.startswith(f"{condition}__")
        ].iloc[::-1]
        y = np.arange(len(group))
        means = group.mean_log_error_difference.to_numpy()
        errors = np.vstack((means - group.ci95_low, group.ci95_high - means))
        ax.errorbar(means, y, xerr=errors, fmt="o", capsize=3)
        ax.axvline(0, color="black", linestyle="--", linewidth=1)
        labels = [
            "{} vs {}".format(
                row.focus_representation.replace(f"{condition}__", "").replace("__", " "),
                row.comparator_representation.replace(f"{condition}__", "").replace("__", " "),
            )
            for row in group.itertuples()
        ]
        ax.set_yticks(y, labels, fontsize=8)
        ax.set_title(condition)
        ax.set_xlabel("Comparator minus focus\n(positive favors focus)")
    axes[0].set_ylabel("Retention comparison")
    fig.suptitle("Pilot 4i — Fresh retention comparisons at budget 200")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output_dir / "pilot4i_fresh_retention_comparisons.png", dpi=180)
    plt.close(fig)

    representations = [
        representation_name("sampled_lookahead", "single_multi"),
        representation_name("sampled_lookahead", "top3_multi", "matched135"),
        representation_name("sampled_lookahead", "top3_multi", "full375"),
        representation_name("sampled_lookahead", "task_diverse3", "matched135"),
        representation_name("sampled_lookahead", "task_diverse3", "full375"),
        "reference__initial", "reference__supplied_area",
    ]
    subset = raw[(raw.stage == stage) & raw.representation.isin(representations)]
    overall = subset.groupby(["budget", "representation"]).log1p_nrmse.mean().reset_index()
    fig, ax = plt.subplots(figsize=(11, 7))
    for representation in representations:
        group = overall[overall.representation == representation].sort_values("budget")
        ax.plot(group.budget, group.log1p_nrmse, marker="o", label=representation)
    ax.set_xscale("log")
    ax.set_xlabel("Final-task training configurations (log scale)")
    ax.set_ylabel("Mean log(1 + NRMSE); lower is better")
    ax.set_title("Pilot 4i — Lookahead retention and sample efficiency on fresh replicates")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "pilot4i_sample_efficiency.png", dpi=180)
    plt.close(fig)

    area = area_comparisons[
        (area_comparisons.stage == stage)
        & (area_comparisons.budget == PRIMARY_BUDGET)
        & (area_comparisons.replicates >= 2)
    ].copy()
    area["label"] = (
        area.condition + "\n" + area.integration_mode + "\n"
        + area.eligible_runs.astype(int).astype(str) + " runs"
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(area))
    means = area.mean_log_error_difference.to_numpy()
    errors = np.vstack((means - area.ci95_low, area.ci95_high - means))
    ax.errorbar(x, means, yerr=errors, fmt="o", capsize=5)
    ax.axhline(0, color="black", linestyle="--", linewidth=1)
    ax.set_xticks(x, area.label)
    ax.set_ylabel("Top-three minus forced-area log error\n(positive favors forced area)")
    ax.set_title("Pilot 4i — Fresh forced-area integration at budget 200")
    fig.tight_layout()
    fig.savefig(output_dir / "pilot4i_area_forced_integration.png", dpi=180)
    plt.close(fig)

    representations = [
        representation_name("sampled_lookahead", "single_multi"),
        representation_name("sampled_lookahead", "top3_multi", "matched135"),
        representation_name("sampled_lookahead", "top3_multi", "full375"),
        representation_name("sampled_lookahead", "task_diverse3", "matched135"),
        "reference__initial", "reference__supplied_area",
    ]
    subset = raw[
        (raw.stage == stage) & (raw.budget == PRIMARY_BUDGET)
        & raw.representation.isin(representations)
    ]
    family = subset.groupby(["test_family", "representation"]).log1p_nrmse.mean().unstack()
    fig, ax = plt.subplots(figsize=(12, 7))
    x = np.arange(len(FAMILIES))
    width = 0.13
    for index, representation in enumerate(representations):
        ax.bar(
            x + (index - (len(representations) - 1) / 2) * width,
            family.loc[FAMILIES, representation], width, label=representation,
        )
    ax.set_xticks(x, FAMILIES)
    ax.set_ylabel("Mean log(1 + NRMSE); lower is better")
    ax.set_title("Pilot 4i — Fresh family transfer at budget 200")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "pilot4i_family_transfer.png", dpi=180)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=DEFAULT_REPLICATES)
    parser.add_argument("--output-dir", type=Path, default=SCRIPT_DIR)
    return parser.parse_args()


def main():
    started = time.time()
    args = parse_args()
    if args.replicates < 2 or args.replicates > DEFAULT_REPLICATES:
        raise ValueError("Use between 2 and 20 replicates per stage")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    parser_checks = core.validate_parser_and_root()
    invariance = pd.concat([
        core.validate_invariance(), validate_multi_block_invariance()
    ], ignore_index=True)
    required = invariance[invariance.required_invariant]
    if not required.passes.all():
        raise RuntimeError("A required representation-invariance check failed")

    frozen_candidates = pd.read_csv(
        PILOT4H_DIR / "pilot4h_confirmatory_fresh_candidate_scores.csv"
    )
    frozen_candidates = frozen_candidates[
        frozen_candidates.replicate < EXPLORATORY_REPLICATE_START + args.replicates
    ].copy()
    frozen_candidates["stage"] = "exploratory_4h"

    results = {}
    reproduction = None
    for stage in STAGES:
        result = run_stage(
            stage, args.replicates,
            frozen_candidates=frozen_candidates if stage == "exploratory_4h" else None,
        )
        results[stage] = result
        result["candidates"].to_csv(
            args.output_dir / f"pilot4i_{stage}_candidate_scores.csv", index=False
        )
        result["selections"].to_csv(
            args.output_dir / f"pilot4i_{stage}_selected_sets.csv", index=False
        )
        result["raw"].to_csv(
            args.output_dir / f"pilot4i_{stage}_raw_results.csv", index=False
        )
        if stage == "exploratory_4h":
            reproduction = validate_stage_a_reproduction(result, PILOT4H_DIR)
            print(json.dumps({"pilot4h_reproduction": reproduction}, indent=2), flush=True)
        else:
            result["fresh_proposals"].to_csv(
                args.output_dir / "pilot4i_fresh_proposal_history.csv", index=False
            )
            result["fresh_search"].to_csv(
                args.output_dir / "pilot4i_fresh_search_summary.csv", index=False
            )

    candidates = pd.concat([results[stage]["candidates"] for stage in STAGES], ignore_index=True)
    selections = pd.concat([results[stage]["selections"] for stage in STAGES], ignore_index=True)
    raw = pd.concat([results[stage]["raw"] for stage in STAGES], ignore_index=True)
    fresh_proposals = results["confirmatory_fresh"]["fresh_proposals"]
    fresh_search = results["confirmatory_fresh"]["fresh_search"]
    validate_outputs(candidates, selections, raw, fresh_proposals, fresh_search, args.replicates)

    overall, by_family = core.make_summaries(raw)
    comparisons = mechanism_comparisons(raw)
    area_comparisons = area_forced_comparisons(raw)
    activity, overlaps = selection_summaries(selections)
    candidates.to_csv(args.output_dir / "pilot4i_candidate_scores.csv", index=False)
    selections.to_csv(args.output_dir / "pilot4i_selected_sets.csv", index=False)
    raw.to_csv(args.output_dir / "pilot4i_raw_results.csv", index=False)
    overall.to_csv(args.output_dir / "pilot4i_summary_overall.csv", index=False)
    by_family.to_csv(args.output_dir / "pilot4i_summary_by_family.csv", index=False)
    comparisons.to_csv(args.output_dir / "pilot4i_paired_comparisons.csv", index=False)
    area_comparisons.to_csv(args.output_dir / "pilot4i_area_forced_comparisons.csv", index=False)
    activity.to_csv(args.output_dir / "pilot4i_selection_activity.csv", index=False)
    overlaps.to_csv(args.output_dir / "pilot4i_set_overlaps.csv", index=False)
    invariance.to_csv(args.output_dir / "pilot4i_invariance_checks.csv", index=False)
    save_figures(raw, comparisons, area_comparisons, args.output_dir)

    metadata = {
        "pilot": "4i",
        "replicates_per_stage": args.replicates,
        "stages": STAGES,
        "exploratory_replicates": list(range(
            EXPLORATORY_REPLICATE_START, EXPLORATORY_REPLICATE_START + args.replicates
        )),
        "fresh_replicates": list(range(
            FRESH_REPLICATE_START, FRESH_REPLICATE_START + args.replicates
        )),
        "retention_rules": RETENTION_RULES,
        "search_conditions": SEARCH_CONDITIONS,
        "frozen_exploratory_search_runs": args.replicates * len(FAMILIES) * 3,
        "fresh_search_runs": len(fresh_search),
        "fresh_proposal_evaluations": len(fresh_proposals),
        "unique_run_candidate_scores": len(candidates),
        "terminal_set_selections": len(selections),
        "final_representations_per_replicate_fold": 32,
        "final_evaluations": len(raw),
        "final_evaluations_per_stage": len(raw) // 2,
        "matched_three_block_feature_count": 135,
        "full_three_block_feature_count": 375,
        "matched_order_statistic_indices": MATCHED_INDICES.tolist(),
        "primary_comparison": (
            "confirmatory_fresh sampled_lookahead top3_multi matched135 "
            "versus single_multi at budget 200"
        ),
        "positive_difference": "comparator log error minus focus log error; positive favors focus",
        "new_search_mechanism": False,
        "new_stability_or_ratio_guard": False,
        "parser_checks": parser_checks,
        "required_invariance_checks": int(invariance.required_invariant.sum()),
        "multi_block_invariance_checks": int(len(validate_multi_block_invariance())),
        "maximum_required_invariance_discrepancy": float(
            required.max_absolute_difference.max()
        ),
        "pilot4h_reproduction": reproduction,
        "runtime_seconds": time.time() - started,
        "software": {
            "python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scipy": scipy.__version__,
            "sklearn": sklearn.__version__, "platform": platform.platform(),
        },
    }
    with open(args.output_dir / "pilot4i_metadata.json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
