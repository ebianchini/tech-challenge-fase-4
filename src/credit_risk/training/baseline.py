"""Stratified partitions, fitted pipelines and offline default-risk evaluation."""

from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from credit_risk.monitoring.events import record_inference, record_scoring_failure
from credit_risk.training.artifacts import PipelineError
from credit_risk.training.contracts import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    ContractError,
    validate_features,
)


def make_splits(frame: pd.DataFrame, seed: int) -> dict[str, list[int]]:
    positions = np.arange(len(frame))
    labels = frame[TARGET].to_numpy(dtype=int)
    try:
        train, rest = train_test_split(
            positions, test_size=0.30, random_state=seed, stratify=labels
        )
        validation, test = train_test_split(
            rest, test_size=0.5, random_state=seed, stratify=labels[rest]
        )
    except ValueError:
        raise PipelineError("Dataset does not support a stratified 70/15/15 split") from None
    splits = {
        name: sorted(indices.tolist())
        for name, indices in (("train", train), ("validation", validation), ("test", test))
    }
    verify_splits(frame, splits)
    return splits


def verify_splits(frame: pd.DataFrame, splits: dict[str, list[int]]) -> None:
    if set(splits) != {"train", "validation", "test"}:
        raise PipelineError("Split manifest is incomplete")
    positions = [index for indices in splits.values() for index in indices]
    if sorted(positions) != list(range(len(frame))):
        raise PipelineError("Split manifest contains overlap, missing rows or invalid positions")
    if any(set(frame.iloc[indices][TARGET]) != {0, 1} for indices in splits.values()):
        raise PipelineError("Each split requires both target classes")


def fit_models(features: pd.DataFrame, target: pd.Series, seed: int, max_iter: int) -> dict:
    features = validate_features(features)
    labels = target.to_numpy(dtype=int)
    models = {}
    for name, estimator in {
        "dummy": DummyClassifier(strategy="prior"),
        "logistic": LogisticRegression(max_iter=max_iter, random_state=seed),
    }.items():
        preprocessing = ColumnTransformer(
            [
                ("numeric", StandardScaler(), list(NUMERIC_FEATURES)),
                ("categorical", OneHotEncoder(handle_unknown="ignore"), list(CATEGORICAL_FEATURES)),
            ]
        )
        pipeline = Pipeline([("preprocess", preprocessing), ("classifier", estimator)])
        models[name] = pipeline.fit(features, labels)
    return models


def predict_default(
    model: Pipeline, features: pd.DataFrame, *, model_version: str | None = None
) -> np.ndarray:
    try:
        features = validate_features(features)
    except ContractError:
        record_scoring_failure("invalid_features")
        raise
    start = perf_counter()
    try:
        default_column = model.classes_.tolist().index(0)
        probabilities = model.predict_proba(features)[:, default_column]
    except Exception:
        record_scoring_failure("inference_failed")
        raise
    finally:
        if model_version is not None:
            record_inference(model_version, perf_counter() - start)
    if not (np.isfinite(probabilities) & (probabilities >= 0) & (probabilities <= 1)).all():
        record_scoring_failure("invalid_probability")
        raise PipelineError("Model returned invalid default probabilities")
    return probabilities


def evaluate(target: pd.Series, probabilities: np.ndarray, threshold: float) -> dict:
    default = target.eq(0).to_numpy(dtype=int)
    predicted = probabilities >= threshold
    precision, recall, _ = precision_recall_curve(default, probabilities)
    observed, estimated = calibration_curve(default, probabilities, n_bins=10, strategy="uniform")
    return {
        "metrics": {
            "pr_auc": float(np.trapezoid(precision[::-1], recall[::-1])),
            "average_precision": float(average_precision_score(default, probabilities)),
            "roc_auc": float(roc_auc_score(default, probabilities))
            if len(np.unique(default)) == 2
            else None,
            "default_precision": float(precision_score(default, predicted, zero_division=0)),
            "default_recall": float(recall_score(default, predicted, zero_division=0)),
            "default_f1": float(f1_score(default, predicted, zero_division=0)),
            "brier_score": float(brier_score_loss(default, probabilities)),
            "log_loss": float(log_loss(default, probabilities, labels=[0, 1])),
        },
        "class_order": ["repaid", "default"],
        "support": {"repaid": int((default == 0).sum()), "default": int(default.sum())},
        "confusion_matrix": confusion_matrix(default, predicted, labels=[0, 1]).tolist(),
        "calibration": {
            "strategy": "uniform",
            "requested_bins": 10,
            "mean_predicted_default_probability": estimated.tolist(),
            "observed_default_fraction": observed.tolist(),
        },
    }
