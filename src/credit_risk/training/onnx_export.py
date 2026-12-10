"""Export and verify the trained logistic baseline for API inference."""

import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType, StringTensorType
from sklearn.pipeline import Pipeline

from credit_risk.domain.features import (
    CATEGORICAL_FEATURES,
    CONTRACT_VERSION,
    FEATURES,
    NUMERIC_FEATURES,
)
from credit_risk.infrastructure.onnx_model import MANIFEST_VERSION, OnnxRiskModel
from credit_risk.training.artifacts import PipelineError, json_bytes, sha256, write_bytes
from credit_risk.training.contracts import validate_features


def export_logistic_onnx(
    model: Pipeline,
    verification_frame: pd.DataFrame,
    output: Path,
    probability_atol: float,
) -> dict:
    if not math.isfinite(probability_atol) or probability_atol <= 0:
        raise PipelineError("ONNX probability tolerance must be finite and positive")
    classes = [int(value) for value in model.classes_]
    if classes != [0, 1]:
        raise PipelineError("The baseline must expose classes [0, 1] before ONNX export")

    probes = validate_features(verification_frame.loc[:, list(FEATURES)].copy())
    if probes.empty:
        raise PipelineError("ONNX equivalence requires a non-empty validation split")
    unseen = probes.head(min(len(probes), 32)).copy()
    for column in CATEGORICAL_FEATURES:
        unseen[column] = "__unseen_category__"
    probes = pd.concat([probes, unseen], ignore_index=True)

    initial_types = [(name, FloatTensorType([None, 1])) for name in NUMERIC_FEATURES] + [
        (name, StringTensorType([None, 1])) for name in CATEGORICAL_FEATURES
    ]
    classifier = model.named_steps["classifier"]
    try:
        converted = convert_sklearn(
            model,
            initial_types=initial_types,
            options={id(classifier): {"zipmap": False}},
            target_opset=17,
        )
        model_bytes = converted.SerializeToString()
        session = ort.InferenceSession(model_bytes, providers=["CPUExecutionProvider"])
    except (RuntimeError, ValueError, TypeError) as error:
        raise PipelineError(f"ONNX conversion failed ({type(error).__name__})") from None

    output_metadata = session.get_outputs()
    label_outputs = [
        item for item in output_metadata if item.type == "tensor(int64)" and len(item.shape) == 1
    ]
    probability_outputs = [
        item
        for item in output_metadata
        if item.type == "tensor(float)" and len(item.shape) == 2 and item.shape[1] == 2
    ]
    if len(label_outputs) != 1 or len(probability_outputs) != 1:
        raise PipelineError("ONNX conversion produced incompatible classifier outputs")

    model_digest = sha256(model_bytes)
    model_file = f"{model_digest}.onnx"
    manifest = {
        "format_version": MANIFEST_VERSION,
        "contract_version": CONTRACT_VERSION,
        "features": list(FEATURES),
        "model_version": model_digest,
        "model_sha256": model_digest,
        "class_order": classes,
        "default_class": 0,
        "label_output": label_outputs[0].name,
        "probability_output": probability_outputs[0].name,
        "probability_atol": probability_atol,
        "equivalence": {
            "probability_atol": probability_atol,
            "max_absolute_probability_error": 0.0,
            "predicted_classes_match_exactly": True,
            "verification_rows": len(probes),
            "includes_unseen_categories": True,
        },
        "model_file": model_file,
    }

    try:
        runtime_model = OnnxRiskModel.from_artifacts(model_bytes, manifest)
        actual_probabilities, actual_classes = runtime_model.predict(
            probes.to_dict(orient="records")
        )
    except (RuntimeError, ValueError) as error:
        raise PipelineError(f"ONNX validation failed ({type(error).__name__})") from None

    default_index = classes.index(0)
    expected_probabilities = model.predict_proba(probes)[:, default_index]
    expected_classes = model.predict(probes).astype(int)
    max_absolute_error = float(np.max(np.abs(expected_probabilities - actual_probabilities)))
    classes_match = bool(np.array_equal(expected_classes, actual_classes))
    if (
        not np.allclose(
            expected_probabilities,
            actual_probabilities,
            rtol=0,
            atol=probability_atol,
        )
        or not classes_match
    ):
        raise PipelineError("ONNX equivalence gate failed")

    manifest["equivalence"] = {
        "probability_atol": probability_atol,
        "max_absolute_probability_error": max_absolute_error,
        "predicted_classes_match_exactly": classes_match,
        "verification_rows": len(probes),
        "includes_unseen_categories": True,
    }
    output.mkdir(parents=True, exist_ok=True)
    write_bytes(output / model_file, model_bytes)
    manifest_bytes = json_bytes(manifest)
    write_bytes(output / "manifest.json", manifest_bytes)
    return manifest
