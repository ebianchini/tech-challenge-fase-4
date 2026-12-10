"""Stage 1 orchestration shared by the CLI, DVC and Airflow."""

import hashlib
import io
import math
import pickle
import platform
import re
import subprocess
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import pandas as pd

from credit_risk.monitoring.events import record_contract_failure, record_model, record_rows
from credit_risk.training.artifacts import (
    PipelineError,
    json_bytes,
    read_json,
    sha256,
    write_bytes,
    write_json,
)
from credit_risk.training.baseline import (
    evaluate,
    fit_models,
    make_splits,
    predict_default,
    verify_splits,
)
from credit_risk.training.contracts import (
    CATEGORY_DOMAINS,
    FEATURES,
    TARGET,
    ContractError,
    read_source,
    schema_manifest,
)

DEFAULT_SOURCE = Path("data/raw/loan_dataset_20000.csv")
DVC_POINTER = DEFAULT_SOURCE.with_suffix(".csv.dvc")


def profile(frame: pd.DataFrame) -> dict:
    numeric = frame.select_dtypes(include="number")
    return {
        "rows": len(frame),
        "columns": len(frame.columns),
        "dtypes": frame.dtypes.astype(str).to_dict(),
        "null_counts": frame.isna().sum().to_dict(),
        "exact_duplicate_rows": int(frame.duplicated(keep=False).sum()),
        "numeric_ranges": {
            name: {"min": float(numeric[name].min()), "max": float(numeric[name].max())}
            for name in numeric
        },
        "domain_counts": {
            name: {str(value): int(count) for value, count in frame[name].value_counts().items()}
            for name in (*CATEGORY_DOMAINS, TARGET)
        },
        "consistency_review": {
            "monthly_annual_income_difference_over_0_12": int(
                ((frame.monthly_income * 12 - frame.annual_income).abs() > 0.12).sum()
            ),
            "current_balance_over_credit_limit": int(
                (frame.current_balance > frame.total_credit_limit).sum()
            ),
        },
    }


def load_params(path: Path) -> dict:
    params = read_json(path)
    if not isinstance(params, dict) or set(params) != {
        "seed",
        "evaluation_threshold",
        "logistic_max_iter",
        "onnx_probability_atol",
    }:
        raise PipelineError(
            "Expected seed, evaluation_threshold, logistic_max_iter and onnx_probability_atol"
        )
    seed = params["seed"]
    threshold = params["evaluation_threshold"]
    max_iter = params["logistic_max_iter"]
    onnx_probability_atol = params["onnx_probability_atol"]
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise PipelineError("seed must be an unsigned 32-bit integer")
    if type(threshold) not in (int, float) or not 0 < threshold < 1 or not math.isfinite(threshold):
        raise PipelineError("evaluation_threshold must be a finite number in (0, 1)")
    if type(max_iter) is not int or max_iter < 1:
        raise PipelineError("logistic_max_iter must be a positive integer")
    if (
        type(onnx_probability_atol) not in (int, float)
        or not math.isfinite(onnx_probability_atol)
        or onnx_probability_atol <= 0
    ):
        raise PipelineError("onnx_probability_atol must be finite and positive")
    return params


def source_identity(source: Path, content: bytes) -> dict:
    actual = hashlib.md5(content, usedforsecurity=False).hexdigest()
    expected = None
    if DVC_POINTER.is_file():
        match = re.search(r"\bmd5: ([a-f0-9]{32})\b", DVC_POINTER.read_text(encoding="utf-8"))
        expected = match.group(1) if match else None
    if source.resolve() == DEFAULT_SOURCE.resolve() and actual != expected:
        raise PipelineError("Source hash does not match the DVC pointer")
    return {
        "sha256": sha256(content),
        "md5": actual,
        "bytes": len(content),
        "dvc_pointer": DVC_POINTER.as_posix() if actual == expected else None,
        "origin": "dvc_reference" if actual == expected else "alternate_input",
    }


def code_identity() -> dict:
    paths = sorted(Path(__file__).parent.glob("*.py"))
    hashes = {path.name: sha256(path.read_bytes()) for path in paths}
    lockfile = Path("uv.lock")
    return {
        "training_source_sha256": sha256(json_bytes(hashes)),
        "uv_lock_sha256": sha256(lockfile.read_bytes()) if lockfile.is_file() else None,
        "python": platform.python_version(),
        "platform": platform.system(),
        "architecture": platform.machine(),
        "packages": {
            package: version(package)
            for package in (
                "pandera",
                "pandas",
                "numpy",
                "scikit-learn",
                "mlflow",
                "evidently",
                "skl2onnx",
                "onnxruntime",
            )
        },
    }


def git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=False, capture_output=True, text=True, timeout=5
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


class PipelineRun:
    def __init__(self, source: Path, output: Path, params: Path):
        if not source.is_file():
            raise PipelineError(
                "Dataset missing. Restore the DVC source or supply an explicit --source"
            )
        self.content = source.read_bytes()
        self.output = output
        self.params = load_params(params)
        identity = {
            "source": source_identity(source, self.content),
            "parameters": self.params,
            "code": code_identity(),
            "schema": schema_manifest(),
        }
        self.execution = sha256(json_bytes(identity))
        self.lineage = dict(identity, execution=self.execution, git_commit=git_commit())

    def save(self, name: str, data: dict) -> None:
        write_json(self.output / name, {"lineage": self.lineage, **data})

    def load(self, name: str) -> dict:
        path = self.output / name
        if not path.is_file():
            raise PipelineError(f"Required pipeline artifact is missing ({name})")
        data = read_json(path)
        if data["lineage"]["execution"] != self.execution:
            raise PipelineError(f"Pipeline artifact is out of date ({name})")
        return data

    def validate(self) -> None:
        frame = self._read_source()
        record_rows(len(frame))
        self.save("contract.json", {"status": "valid", "rows": len(frame)})

    def _read_source(self) -> pd.DataFrame:
        try:
            return read_source(self.content)
        except ContractError as error:
            record_contract_failure(error.violations, error.rows)
            raise

    def validated_frame(self) -> pd.DataFrame:
        self.load("contract.json")
        return self._read_source()

    def profile_data(self) -> None:
        frame = self.validated_frame()
        self.save("profile.json", profile(frame))
        record_rows(len(frame))

    def split(self) -> None:
        frame = self.validated_frame()
        self.load("profile.json")
        partitions = make_splits(frame, self.params["seed"])
        self.save(
            "splits.json",
            {
                "positions": partitions,
                "reference": "train",
                "holdout": "test",
                "counts": {name: len(indices) for name, indices in partitions.items()},
                "target_counts": {
                    name: {
                        str(value): int(count)
                        for value, count in frame.iloc[indices][TARGET].value_counts().items()
                    }
                    for name, indices in partitions.items()
                },
            },
        )
        record_rows(len(frame))

    def partitions(self) -> dict[str, pd.DataFrame]:
        frame = self.validated_frame()
        positions = self.load("splits.json")["positions"]
        verify_splits(frame, positions)
        return {name: frame.iloc[indices].copy() for name, indices in positions.items()}

    def _split_fingerprint(self) -> str:
        return sha256(json_bytes(self.load("splits.json")["positions"]))

    def fit(self) -> None:
        from credit_risk.training.onnx_export import export_logistic_onnx

        split_fingerprint = self._split_fingerprint()
        partitions = self.partitions()
        train = partitions["train"]
        models = fit_models(
            train[list(FEATURES)],
            train[TARGET],
            self.params["seed"],
            self.params["logistic_max_iter"],
        )
        onnx_manifest = export_logistic_onnx(
            models["logistic"],
            partitions["validation"][list(FEATURES)],
            self.output / "fit/onnx",
            self.params["onnx_probability_atol"],
        )
        fingerprints = {}
        bundle = io.BytesIO()
        with ZipFile(bundle, "w") as archive:
            for name, model in models.items():
                content = pickle.dumps(model, protocol=5)
                digest = sha256(content)
                archive.writestr(ZipInfo(f"{digest}.pkl"), content)
                fingerprints[name] = digest
        write_bytes(self.output / "fit/pipelines.zip", bundle.getvalue())
        self.save(
            "fit/models.json",
            {
                "models": fingerprints,
                "split_sha256": split_fingerprint,
                "bundle_sha256": sha256(bundle.getvalue()),
                "onnx": {
                    "model_version": onnx_manifest["model_version"],
                    "model_file": onnx_manifest["model_file"],
                    "manifest_sha256": sha256(
                        (self.output / "fit/onnx/manifest.json").read_bytes()
                    ),
                    "probability_atol": self.params["onnx_probability_atol"],
                },
                "classifiers": {
                    name: model.named_steps["classifier"].get_params(deep=False)
                    for name, model in models.items()
                },
                "registry_status": "exploratory_only",
            },
        )
        record_rows(len(train))
        record_model(fingerprints["logistic"])

    def model_bundle(self) -> tuple[dict, bytes]:
        self.load("contract.json")
        manifest = self.load("fit/models.json")
        if manifest.get("split_sha256") != self._split_fingerprint():
            raise PipelineError("Model bundle belongs to a different split")
        bundle = (self.output / "fit/pipelines.zip").read_bytes()
        if sha256(bundle) != manifest["bundle_sha256"]:
            raise PipelineError("Model bundle fingerprint mismatch")
        onnx_manifest_path = self.output / "fit/onnx/manifest.json"
        try:
            onnx_manifest = read_json(onnx_manifest_path)
            onnx_model = (self.output / "fit/onnx" / onnx_manifest["model_file"]).read_bytes()
        except (OSError, KeyError, TypeError, ValueError):
            raise PipelineError("ONNX model artifacts are incomplete") from None
        if (
            sha256(onnx_manifest_path.read_bytes()) != manifest["onnx"]["manifest_sha256"]
            or onnx_manifest["model_version"] != manifest["onnx"]["model_version"]
            or sha256(onnx_model) != manifest["onnx"]["model_version"]
        ):
            raise PipelineError("ONNX model artifact fingerprint mismatch")
        return manifest, bundle

    def models(self) -> dict:
        manifest, bundle = self.model_bundle()
        models = {}
        with ZipFile(io.BytesIO(bundle)) as archive:
            for name, digest in manifest["models"].items():
                content = archive.read(f"{digest}.pkl")
                if sha256(content) != digest:
                    raise PipelineError("Model artifact fingerprint mismatch")
                # The bundle is produced by this pipeline in the private workspace.
                models[name] = pickle.loads(content)
        return models

    def evaluate(self) -> None:
        partitions = self.partitions()
        models = self.models()
        manifest = self.load("fit/models.json")
        fingerprints = manifest["models"]
        threshold = self.params["evaluation_threshold"]
        scores = {
            split: {
                name: evaluate(
                    partitions[split][TARGET],
                    predict_default(
                        model, partitions[split][list(FEATURES)], model_version=fingerprints[name]
                    ),
                    threshold,
                )
                for name, model in models.items()
            }
            for split in ("validation", "test")
        }
        self.save(
            "evaluation.json",
            {
                "results": scores,
                "models": fingerprints,
                "split_sha256": manifest["split_sha256"],
                "evaluation_threshold": threshold,
                "threshold_purpose": "offline_diagnostic_only",
                "pr_auc_method": "trapezoidal_precision_recall_curve",
                "limitations": [
                    "Exploratory comparison without approved promotion gates",
                    "No observation dates or temporal holdout available",
                    "Availability of baseline features at scoring time is provisional",
                    "No subgroup evaluation or recalibration performed",
                ],
            },
        )
        record_rows(len(partitions["validation"]) + len(partitions["test"]))

    def load_evaluation(self, model_manifest: dict) -> dict:
        evaluation = self.load("evaluation.json")
        if evaluation["models"] != model_manifest["models"]:
            raise PipelineError("Evaluation refers to a different model artifact")
        if evaluation.get("split_sha256") != model_manifest["split_sha256"]:
            raise PipelineError("Evaluation belongs to a different split")
        return evaluation
