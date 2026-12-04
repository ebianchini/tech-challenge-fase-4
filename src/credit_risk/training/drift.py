"""Offline drift tasks called by the Airflow DAG after the baseline passes validation."""

import re

import numpy as np
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset
from scipy.stats import chi2_contingency, ks_2samp

from credit_risk.training.artifacts import PipelineError, write_bytes
from credit_risk.training.baseline import evaluate, predict_default
from credit_risk.training.contracts import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, TARGET
from credit_risk.training.pipeline import PipelineRun

SCENARIOS = ("data", "concept")
PERIODS = ("T0", "T1", "T2")
LEVELS = {"data": (0, 250, 500), "concept": (0, 500, 1000)}
LIMITATION = "Simulacao sintetica com particao de teste, sem outcomes futuros observados."


def simulate(run: PipelineRun, scenario: str) -> None:
    holdout = run.partitions()["test"]
    run.load("evaluation.json")
    if scenario == "data":
        eligible = holdout.index[holdout.employment_status == "Employed"].to_numpy()
    else:
        eligible = holdout.index[holdout[TARGET] == 1].to_numpy()

    counts = []
    for points in LEVELS[scenario]:
        count, remainder = divmod(points * len(holdout), 10_000)
        if remainder or count > len(eligible):
            raise PipelineError(f"Holdout cannot represent the configured {scenario} drift exactly")
        counts.append(count)
    selected = np.random.default_rng(run.params["seed"]).permutation(eligible)
    run.save(
        f"drift/{scenario}/scenario.json",
        {
            "scenario": scenario,
            "limitation": LIMITATION,
            "holdout_rows": len(holdout),
            "periods": {
                period: {
                    "basis_points": points,
                    "selected_positions": sorted(selected[:count].tolist()),
                }
                for period, points, count in zip(PERIODS, LEVELS[scenario], counts, strict=True)
            },
        },
    )


def snapshot(holdout: pd.DataFrame, scenario: str, specification: dict) -> pd.DataFrame:
    frame = holdout.copy()
    selected = specification["selected_positions"]
    if scenario == "data":
        salaries = ["annual_income", "monthly_income"]
        frame[salaries] *= 1 + specification["basis_points"] / 10_000
        frame.loc[selected, "employment_status"] = "Unemployed"
    else:
        frame.loc[selected, TARGET] = 0
    return frame


def score_scenarios(run: PipelineRun) -> None:
    holdout = run.partitions()["test"]
    model = run.models()["logistic"]
    for scenario in SCENARIOS:
        manifest = run.load(f"drift/{scenario}/scenario.json")
        results = {}
        for period, specification in manifest["periods"].items():
            frame = snapshot(holdout, scenario, specification)
            scores = predict_default(model, frame[list(FEATURES)])
            counts, bins = np.histogram(scores, bins=np.linspace(0, 1, 11))
            results[period] = {
                "default_prevalence": float(frame[TARGET].eq(0).mean()),
                "unemployed_fraction": float(frame.employment_status.eq("Unemployed").mean()),
                "income_means": frame[["annual_income", "monthly_income"]].mean().to_dict(),
                "score_histogram": {"bin_edges": bins.tolist(), "counts": counts.tolist()},
                "evaluation": evaluate(frame[TARGET], scores, run.params["evaluation_threshold"]),
            }
        run.save(
            f"drift/{scenario}/scores.json",
            {
                "results": results,
                "limitation": LIMITATION,
                "synthetic_labels": scenario == "concept",
                "model": run.load("fit/models.json")["models"]["logistic"],
            },
        )


def column_tests(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    numeric = {}
    for column in NUMERIC_FEATURES:
        old = reference[column].to_numpy(dtype=float)
        new = current[column].to_numpy(dtype=float)
        quantiles = np.unique(np.quantile(old, np.arange(1, 10) / 10))
        bins = np.r_[-np.inf, quantiles, np.inf]
        ref_counts = np.histogram(old, bins=bins)[0]
        cur_counts = np.histogram(new, bins=bins)[0]
        # Add half a count to each bin to make empty bins comparable.
        expected = (ref_counts + 0.5) / (len(old) + len(ref_counts) * 0.5)
        actual = (cur_counts + 0.5) / (len(new) + len(cur_counts) * 0.5)
        ks = ks_2samp(old, new, method="asymp")
        numeric[column] = {
            "psi": float(np.sum((actual - expected) * np.log(actual / expected))),
            "reference_quantile_edges": quantiles.tolist(),
            "reference_counts": ref_counts.tolist(),
            "current_counts": cur_counts.tolist(),
            "ks_statistic": float(ks.statistic),
            "ks_p_value": float(ks.pvalue),
        }

    categorical = {}
    for column in CATEGORICAL_FEATURES:
        counts = (
            pd.concat([reference[column].value_counts(), current[column].value_counts()], axis=1)
            .fillna(0)
            .astype(int)
        )
        old, new = counts.iloc[:, 0].to_dict(), counts.iloc[:, 1].to_dict()
        test = None
        if len(counts) >= 2:
            result = chi2_contingency(counts.to_numpy().T, correction=False)
            if (result.expected_freq >= 5).all():
                test = {"statistic": float(result.statistic), "p_value": float(result.pvalue)}
        categorical[column] = {"reference_counts": old, "current_counts": new, "chi_square": test}
    return {"numeric": numeric, "categorical": categorical}


def generate_reports(run: PipelineRun) -> None:
    partitions = run.partitions()
    holdout = partitions["test"]
    model = run.models()["logistic"]
    for scenario in SCENARIOS:
        manifest = run.load(f"drift/{scenario}/scenario.json")
        scores = run.load(f"drift/{scenario}/scores.json")
        if scores["model"] != run.load("fit/models.json")["models"]["logistic"]:
            raise PipelineError("Drift scores refer to a different model artifact")
        dataset_reference = report_dataset(partitions["train"], model, scenario)
        dataset_holdout = report_dataset(holdout, model, scenario)
        comparisons = {}
        for period in PERIODS:
            frame = snapshot(holdout, scenario, manifest["periods"][period])
            comparisons[period] = {"train": column_tests(partitions["train"], frame)}
            if period == "T0":
                continue
            comparisons[period]["T0"] = column_tests(holdout, frame)
            dataset_current = report_dataset(frame, model, scenario)
            for label, dataset in (("train", dataset_reference), ("T0", dataset_holdout)):
                result = Report([DataDriftPreset()]).run(dataset_current, dataset)
                html, body_tags = re.subn(
                    r"(<body\b[^>]*>)",
                    rf"\1<p>{LIMITATION} {scenario} {period} vs {label}.</p>",
                    result.get_html_str(as_iframe=False),
                    count=1,
                    flags=re.IGNORECASE,
                )
                if body_tags != 1:
                    raise PipelineError("Evidently did not render a standalone report")
                write_bytes(
                    run.output / f"drift/{scenario}/{period}-vs-{label}.html", html.encode()
                )
        run.save(
            f"drift/{scenario}/tests.json",
            {
                "comparisons": comparisons,
                "psi_bins": "reference deciles with unique internal edges and 0.5 smoothing",
                "limitations": [
                    LIMITATION,
                    "P-values are exploratory and unadjusted",
                    "Operational alert thresholds are pending approval",
                ],
                "model": scores["model"],
            },
        )


def report_dataset(frame: pd.DataFrame, model, scenario: str) -> Dataset:
    view = frame[list(FEATURES)].copy()
    view["default_probability"] = predict_default(model, view)
    # Evidently passes mixed numeric columns to NumPy's correlation routines.
    view = view.astype(dict.fromkeys(NUMERIC_FEATURES, "float64"))
    categories = list(CATEGORICAL_FEATURES)
    if scenario == "concept":
        view["default_label_for_simulation"] = frame[TARGET].map({0: "default", 1: "repaid"})
        categories.append("default_label_for_simulation")
    definition = DataDefinition(
        numerical_columns=[*NUMERIC_FEATURES, "default_probability"],
        categorical_columns=categories,
    )
    return Dataset.from_pandas(view, data_definition=definition)
