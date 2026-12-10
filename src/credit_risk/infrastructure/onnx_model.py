"""ONNX Runtime adapter for the approved credit-risk scoring contract."""

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import onnxruntime as ort

from credit_risk.application.scoring import InferenceFailure
from credit_risk.domain.features import (
    CATEGORICAL_FEATURES,
    CONTRACT_VERSION,
    FEATURES,
)

MANIFEST_VERSION = 1


class ModelArtifactError(RuntimeError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


class OnnxRiskModel:
    def __init__(
        self,
        session: ort.InferenceSession,
        model_version: str,
        class_order: tuple[int, ...],
        default_index: int,
        label_output: str,
        probability_output: str,
        probability_atol: float,
    ):
        self._session = session
        self.model_version = model_version
        self._class_order = class_order
        self._default_index = default_index
        self._label_output = label_output
        self._probability_output = probability_output
        self._probability_atol = probability_atol

    @classmethod
    def load(cls, model_path: Path, manifest_path: Path) -> "OnnxRiskModel":
        try:
            model_bytes = model_path.read_bytes()
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            raise ModelArtifactError("invalid_model_artifact") from None
        return cls.from_artifacts(model_bytes, manifest)

    @classmethod
    def from_artifacts(cls, model_bytes: bytes, manifest: object) -> "OnnxRiskModel":
        if not isinstance(manifest, dict):
            raise ModelArtifactError("invalid_model_manifest")
        required = {
            "format_version",
            "contract_version",
            "features",
            "model_version",
            "model_sha256",
            "class_order",
            "default_class",
            "label_output",
            "probability_output",
            "probability_atol",
            "equivalence",
            "model_file",
        }
        if set(manifest) != required:
            raise ModelArtifactError("invalid_model_manifest")

        model_digest = hashlib.sha256(model_bytes).hexdigest()
        if (
            type(manifest["format_version"]) is not int
            or manifest["format_version"] != MANIFEST_VERSION
            or manifest["contract_version"] != CONTRACT_VERSION
            or manifest["features"] != list(FEATURES)
            or manifest["model_version"] != model_digest
            or manifest["model_sha256"] != model_digest
            or manifest["model_file"] != f"{model_digest}.onnx"
            or manifest["class_order"] != [0, 1]
            or manifest["default_class"] != 0
            or not isinstance(manifest["label_output"], str)
            or not isinstance(manifest["probability_output"], str)
            or type(manifest["probability_atol"]) not in (int, float)
            or not math.isfinite(manifest["probability_atol"])
            or manifest["probability_atol"] <= 0
            or not isinstance(manifest["equivalence"], dict)
            or manifest["equivalence"].get("probability_atol") != manifest["probability_atol"]
            or manifest["equivalence"].get("predicted_classes_match_exactly") is not True
            or manifest["equivalence"].get("includes_unseen_categories") is not True
        ):
            raise ModelArtifactError("incompatible_model_manifest")
        max_error = manifest["equivalence"].get("max_absolute_probability_error")
        verification_rows = manifest["equivalence"].get("verification_rows")
        if (
            type(max_error) not in (int, float)
            or not math.isfinite(max_error)
            or max_error > manifest["probability_atol"]
            or type(verification_rows) is not int
            or verification_rows < 1
        ):
            raise ModelArtifactError("invalid_model_equivalence")

        try:
            session = ort.InferenceSession(
                model_bytes,
                providers=["CPUExecutionProvider"],
            )
        except (RuntimeError, ValueError):
            raise ModelArtifactError("invalid_onnx_model") from None

        inputs = session.get_inputs()
        if [item.name for item in inputs] != list(FEATURES):
            raise ModelArtifactError("incompatible_model_inputs")
        for item in inputs:
            expected_type = (
                "tensor(string)" if item.name in CATEGORICAL_FEATURES else "tensor(float)"
            )
            if item.type != expected_type or len(item.shape) != 2 or item.shape[1] != 1:
                raise ModelArtifactError("incompatible_model_inputs")

        outputs = {item.name: item for item in session.get_outputs()}
        label_output = outputs.get(manifest["label_output"])
        probability_output = outputs.get(manifest["probability_output"])
        if (
            label_output is None
            or probability_output is None
            or label_output.type != "tensor(int64)"
            or probability_output.type != "tensor(float)"
            or len(label_output.shape) != 1
            or len(probability_output.shape) != 2
            or probability_output.shape[1] != 2
        ):
            raise ModelArtifactError("incompatible_model_outputs")

        return cls(
            session=session,
            model_version=model_digest,
            class_order=(0, 1),
            default_index=0,
            label_output=label_output.name,
            probability_output=probability_output.name,
            probability_atol=float(manifest["probability_atol"]),
        )

    def predict(
        self, applications: Sequence[Mapping[str, object]]
    ) -> tuple[np.ndarray, np.ndarray]:
        if not applications:
            raise InferenceFailure
        try:
            inputs = {
                name: np.asarray(
                    [application[name] for application in applications],
                    dtype=np.object_ if name in CATEGORICAL_FEATURES else np.float32,
                ).reshape(-1, 1)
                for name in FEATURES
            }
            labels, probabilities = self._session.run(
                [self._label_output, self._probability_output],
                inputs,
            )
        except (KeyError, TypeError, ValueError, RuntimeError):
            raise InferenceFailure from None

        labels = np.asarray(labels).reshape(-1)
        probabilities = np.asarray(probabilities)
        if (
            labels.shape != (len(applications),)
            or probabilities.shape != (len(applications), len(self._class_order))
            or not np.isin(labels, self._class_order).all()
            or not np.isfinite(probabilities).all()
            or ((probabilities < 0) | (probabilities > 1)).any()
            or not np.allclose(
                probabilities.sum(axis=1),
                1.0,
                rtol=0,
                atol=self._probability_atol,
            )
        ):
            raise InferenceFailure
        predicted_classes = np.asarray(self._class_order)[np.argmax(probabilities, axis=1)]
        if not np.array_equal(labels, predicted_classes):
            raise InferenceFailure
        return probabilities[:, self._default_index].astype(np.float64), labels

    def predict_default(self, applications: Sequence[Mapping[str, object]]) -> Sequence[float]:
        probabilities, _ = self.predict(applications)
        return probabilities.tolist()
