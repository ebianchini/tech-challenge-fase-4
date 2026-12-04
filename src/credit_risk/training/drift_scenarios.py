"""Versioned drift configuration and reproducible holdout snapshots."""

from pathlib import Path

import numpy as np
import pandas as pd

from credit_risk.monitoring.events import record_rows
from credit_risk.training.artifacts import PipelineError, json_bytes, read_json, sha256, write_json
from credit_risk.training.contracts import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET
from credit_risk.training.pipeline import PipelineRun

SCENARIOS = ("data", "concept")
PERIODS = ("T0", "T1", "T2")
INCOMES = ("annual_income", "monthly_income")
LIMITATION = "Simulação sintética sobre o holdout, sem períodos futuros observados."


def load_config(path: Path) -> dict:
    config = read_json(path)
    if not isinstance(config, dict) or set(config) != {
        "version",
        "seed",
        "data_basis_points",
        "concept_basis_points",
        "paired_resamples",
        "exploratory_alpha",
        "operational_thresholds",
    }:
        raise PipelineError("Invalid drift configuration fields")
    if config["version"] != "1.0":
        raise PipelineError("Unsupported drift configuration version")
    for scenario in SCENARIOS:
        levels = config[f"{scenario}_basis_points"]
        if (
            not isinstance(levels, list)
            or len(levels) != 2
            or any(type(x) is not int for x in levels)
            or not 0 < levels[0] < levels[1] <= 10_000
        ):
            raise PipelineError("Drift basis points must be two positive increasing integers")
    if type(config["seed"]) is not int or not 0 <= config["seed"] < 2**32:
        raise PipelineError("Drift seed must be an unsigned 32-bit integer")
    if type(config["paired_resamples"]) is not int or config["paired_resamples"] < 1:
        raise PipelineError("Paired resamples must be a positive integer")
    alpha = config["exploratory_alpha"]
    if type(alpha) not in (int, float) or not 0 < alpha < 1:
        raise PipelineError("Exploratory alpha must be in (0, 1)")
    thresholds = config["operational_thresholds"]
    if not isinstance(thresholds, dict) or set(thresholds) != {
        "review_reference",
        "psi_minimum",
        "adjusted_p_maximum",
        "pr_auc_drop_minimum",
    }:
        raise PipelineError("Invalid operational threshold fields")
    if any(value is not None for value in thresholds.values()):
        review = thresholds["review_reference"]
        if not isinstance(review, str) or not review.strip():
            raise PipelineError("Operational thresholds require a review reference")
        for name in ("psi_minimum", "adjusted_p_maximum", "pr_auc_drop_minimum"):
            value = thresholds[name]
            upper = 1 if name != "psi_minimum" else float("inf")
            if type(value) not in (int, float) or not 0 < value < upper:
                raise PipelineError("Operational thresholds require valid values for all limits")
    return config


class DriftRun:
    def __init__(self, baseline: PipelineRun, output: Path, config: Path):
        self.baseline = baseline
        self.output = output
        self.config = load_config(config)
        baseline.load("contract.json")
        evaluated = baseline.load("evaluation.json")
        model, _ = baseline.model_bundle()
        if evaluated["models"] != model["models"]:
            raise PipelineError("Drift requires the evaluated baseline artifact")
        self.model = model["models"]["logistic"]
        identity = {
            "baseline_execution": baseline.execution,
            "split_sha256": sha256(json_bytes(baseline.load("splits.json")["positions"])),
            "model_sha256": self.model,
            "drift_config": self.config,
        }
        self.execution = sha256(json_bytes(identity))
        self.lineage = dict(baseline.lineage, **identity, execution=self.execution)

    def save(self, name: str, data: dict) -> None:
        write_json(self.output / name, {"lineage": self.lineage, **data})

    def load(self, name: str) -> dict:
        path = self.output / name
        if not path.is_file():
            raise PipelineError(f"Required drift artifact is missing ({name})")
        data = read_json(path)
        if data["lineage"]["execution"] != self.execution:
            raise PipelineError(f"Drift artifact is out of date ({name})")
        return data


def period_plans(holdout: pd.DataFrame, scenario: str, config: dict) -> dict:
    eligible = (
        holdout.employment_status.eq("Employed") if scenario == "data" else holdout[TARGET].eq(1)
    )
    candidates = holdout.index[eligible].to_numpy()
    levels = (0, *config[f"{scenario}_basis_points"])
    counts = []
    for period, points in zip(PERIODS, levels, strict=True):
        count, remainder = divmod(points * len(holdout), 10_000)
        if remainder:
            raise PipelineError(
                f"{scenario}/{period}: holdout size cannot represent {points} basis points exactly"
            )
        if count > len(candidates):
            raise PipelineError(
                f"{scenario}/{period}: requires {count} eligible rows, found {len(candidates)}"
            )
        counts.append(count)
    # Separate streams keep the two transformations independent under the same recorded seed.
    rng = np.random.default_rng([config["seed"], SCENARIOS.index(scenario)])
    positions = rng.permutation(candidates)
    return {
        period: {"basis_points": points, "selected_positions": sorted(positions[:count].tolist())}
        for period, points, count in zip(PERIODS, levels, counts, strict=True)
    }


def snapshot(holdout: pd.DataFrame, scenario: str, plan: dict) -> pd.DataFrame:
    frame = holdout.copy()
    if not plan["basis_points"]:
        return frame
    selected = plan["selected_positions"]
    if scenario == "data":
        frame[list(INCOMES)] *= 1 + plan["basis_points"] / 10_000
        frame.loc[selected, "employment_status"] = "Unemployed"
    else:
        frame.loc[selected, TARGET] = 0
    return frame


def frame_hash(frame: pd.DataFrame) -> str:
    csv = frame.to_csv(index=True, lineterminator="\n", float_format="%.17g")
    return sha256(csv.encode("utf-8"))


def distribution(frame: pd.DataFrame) -> dict:
    return {
        "numeric": {
            name: stats
            for name, stats in frame[list(NUMERIC_FEATURES)]
            .astype(float)
            .describe()
            .to_dict()
            .items()
        },
        "categorical": {
            name: {str(key): int(value) for key, value in frame[name].value_counts().items()}
            for name in (*CATEGORICAL_FEATURES, TARGET)
        },
    }


def simulate(run: DriftRun, scenario: str) -> None:
    partitions = run.baseline.partitions()
    holdout = partitions["test"]
    plans = period_plans(holdout, scenario, run.config)
    origin, before = frame_hash(holdout), distribution(holdout)
    reference = {
        "rows": len(partitions["train"]),
        "sha256": frame_hash(partitions["train"]),
        "distribution": distribution(partitions["train"]),
    }
    for period, plan in plans.items():
        frame = snapshot(holdout, scenario, plan)
        run.save(
            f"{scenario}/manifests/{period}.json",
            {
                "scenario": scenario,
                "period": period,
                "rows": len(frame),
                "reference": reference,
                "holdout_sha256": origin,
                "snapshot_sha256": frame_hash(frame),
                "features_sha256": frame_hash(frame.drop(columns=TARGET)),
                "label_origin": "synthetic_unobserved"
                if scenario == "concept" and period != "T0"
                else "source_holdout",
                "transformation": plan,
                "before": before,
                "after": distribution(frame),
                "limitation": LIMITATION,
            },
        )
    record_rows(len(holdout))


def verified_snapshots(run: DriftRun, holdout: pd.DataFrame, scenario: str):
    origin = frame_hash(holdout)
    for period, plan in period_plans(holdout, scenario, run.config).items():
        manifest = run.load(f"{scenario}/manifests/{period}.json")
        frame = snapshot(holdout, scenario, plan)
        if (
            manifest["holdout_sha256"] != origin
            or manifest["snapshot_sha256"] != frame_hash(frame)
            or manifest["transformation"] != plan
        ):
            raise PipelineError(f"Drift snapshot does not match its manifest ({scenario}/{period})")
        yield period, manifest, frame
