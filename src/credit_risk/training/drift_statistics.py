"""Distribution comparisons for independent splits and matched synthetic snapshots."""

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

from credit_risk.training.artifacts import PipelineError
from credit_risk.training.contracts import FEATURES

PSI_METHOD = (
    "Unique reference deciles with infinite outer edges, or below/equal/above a constant "
    "reference value. Add 0.5 in each bin before normalizing."
)


def paired_permutation(old: np.ndarray, new: np.ndarray, config: dict, *, ordered: bool) -> dict:
    """Swap values inside each pair and compare the resulting marginal distributions."""
    changed = old != new
    pairs = int(changed.sum())
    method = "paired_permutation_ks" if ordered else "paired_permutation_total_variation"
    if not pairs:
        return {"method": method, "statistic": 0.0, "p_value": 1.0}

    _, support = np.unique(np.r_[old[changed], new[changed]], return_inverse=True)
    left, right = support[:pairs], support[pairs:]
    width = int(support.max()) + 1

    def statistic(signs: np.ndarray) -> float:
        counts = np.bincount(left, weights=signs, minlength=width) - np.bincount(
            right, weights=signs, minlength=width
        )
        gap = np.abs(counts.cumsum()).max() if ordered else np.abs(counts).sum() / 2
        return float(gap / len(old))

    observed = statistic(np.ones(pairs))
    rng = np.random.default_rng(config["seed"])
    resamples = config["paired_resamples"]
    extreme = sum(
        statistic(2 * rng.integers(0, 2, pairs) - 1) >= observed for _ in range(resamples)
    )
    return {"method": method, "statistic": observed, "p_value": (extreme + 1) / (resamples + 1)}


def numeric_test(old: np.ndarray, new: np.ndarray, config: dict, *, paired: bool) -> dict:
    edges = np.unique(np.quantile(old, np.arange(1, 10) / 10))
    if old.min() == old.max():
        value = old[0]
        ref_counts = np.array([0, len(old), 0])
        cur_counts = np.array([(new < value).sum(), (new == value).sum(), (new > value).sum()])
        binning = "below_equal_above_reference_value"
    else:
        bins = np.r_[-np.inf, edges, np.inf]
        ref_counts = np.histogram(old, bins=bins)[0]
        cur_counts = np.histogram(new, bins=bins)[0]
        binning = "reference_deciles"
    expected = (ref_counts + 0.5) / (len(old) + len(ref_counts) * 0.5)
    actual = (cur_counts + 0.5) / (len(new) + len(cur_counts) * 0.5)
    if paired:
        test = paired_permutation(old, new, config, ordered=True)
    else:
        ks = ks_2samp(old, new, method="asymp")
        test = {
            "method": "two_sample_ks_asymptotic",
            "statistic": float(ks.statistic),
            "p_value": float(ks.pvalue),
        }
    return {
        **test,
        "psi": float(np.sum((actual - expected) * np.log(actual / expected))),
        "psi_binning": binning,
        "psi_reference_edges": edges.tolist(),
        "reference_counts": ref_counts.tolist(),
        "current_counts": cur_counts.tolist(),
    }


def categorical_test(old: pd.Series, new: pd.Series, config: dict, *, paired: bool) -> dict:
    counts = pd.concat([old.value_counts(), new.value_counts()], axis=1).fillna(0).astype(int)
    old_counts, new_counts = counts.iloc[:, 0].to_dict(), counts.iloc[:, 1].to_dict()
    if paired:
        test = paired_permutation(
            old.to_numpy(dtype=str), new.to_numpy(dtype=str), config, ordered=False
        )
    else:
        test = {"method": "pearson_chi_square", "statistic": None, "p_value": None}
        if len(counts) < 2:
            test["unavailable"] = "single_category"
        else:
            result = chi2_contingency(counts.to_numpy().T, correction=False)
            if (result.expected_freq >= 5).all():
                statistic = float(result.statistic)
                test.update(
                    statistic=statistic,
                    p_value=float(result.pvalue),
                    cramers_v=(statistic / (len(old) + len(new))) ** 0.5,
                )
            else:
                test["unavailable"] = "expected_count_below_five"
    return {**test, "reference_counts": old_counts, "current_counts": new_counts}


def compare(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    categories: list[str],
    config: dict,
    *,
    paired: bool,
) -> dict:
    if paired and not reference.index.equals(current.index):
        raise PipelineError("Paired comparisons require the same positions in the same order")
    results = {
        name: categorical_test(reference[name], current[name], config, paired=paired)
        if name in categories
        else numeric_test(
            reference[name].to_numpy(dtype=float),
            current[name].to_numpy(dtype=float),
            config,
            paired=paired,
        )
        for name in reference
    }
    family = sorted(
        (test for test in results.values() if test["p_value"] is not None),
        key=lambda test: test["p_value"],
    )
    adjusted = 0.0
    for remaining, test in zip(range(len(family), 0, -1), family, strict=True):
        adjusted = min(1.0, max(adjusted, remaining * test["p_value"]))
        test["holm_p_value"] = adjusted
        test["exploratory_signal"] = adjusted <= config["exploratory_alpha"]
    return {
        "tests": results,
        "sample_design": "paired_holdout" if paired else "disjoint_partitions",
        "reference_rows": len(reference),
        "current_rows": len(current),
        "tested_columns": len(family),
        "exploratory_features": [
            name
            for name, test in results.items()
            if name in FEATURES and test.get("exploratory_signal", False)
        ],
    }
