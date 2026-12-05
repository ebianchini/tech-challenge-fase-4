"""Score synthetic snapshots and produce statistical and Evidently reports."""

import re
from collections import Counter
from html import escape

import numpy as np
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.metrics import MeanValue, RowCount, UniqueValueCount

from credit_risk.monitoring.events import record_drift, record_rows
from credit_risk.training.artifacts import PipelineError, sha256, write_bytes
from credit_risk.training.baseline import evaluate, predict_default
from credit_risk.training.contracts import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, TARGET
from credit_risk.training.drift_scenarios import (
    INCOMES,
    LIMITATION,
    PERIODS,
    SCENARIOS,
    DriftRun,
    verified_snapshots,
)
from credit_risk.training.drift_statistics import PSI_METHOD, compare

SCORE = "default_probability"
INJECTED = {"data": (*INCOMES, "employment_status"), "concept": (TARGET,)}
EVIDENTLY_ID = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-7[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b"
    r"|metric_[0-9a-f]{32}\b"
)


def score_summary(frame: pd.DataFrame, scores: np.ndarray, threshold: float) -> dict:
    counts, bins = np.histogram(scores, bins=np.linspace(0, 1, 11))
    return {
        "rows": len(frame),
        "default_prevalence": float(frame[TARGET].eq(0).mean()),
        "unemployed_fraction": float(frame.employment_status.eq("Unemployed").mean()),
        "income_means": frame[list(INCOMES)].mean().to_dict(),
        "score_histogram": {"bin_edges": bins.tolist(), "counts": counts.tolist()},
        "evaluation": evaluate(frame[TARGET], scores, threshold),
    }


def score_scenarios(run: DriftRun) -> None:
    partitions = run.baseline.partitions()
    model = run.baseline.models()["logistic"]
    threshold = run.baseline.params["evaluation_threshold"]
    train = partitions["train"]
    reference = score_summary(
        train, predict_default(model, train[list(FEATURES)], model_version=run.model), threshold
    )
    for scenario in SCENARIOS:
        results = {}
        for period, manifest, frame in verified_snapshots(run, partitions["test"], scenario):
            results[period] = {
                **score_summary(
                    frame,
                    predict_default(model, frame[list(FEATURES)], model_version=run.model),
                    threshold,
                ),
                "snapshot_sha256": manifest["snapshot_sha256"],
                "label_origin": manifest["label_origin"],
            }
        run.save(
            f"{scenario}/scores.json",
            {
                "reference_train_diagnostic": reference,
                "results": results,
                "limitation": LIMITATION,
                "diagnostic_threshold": threshold,
                "model": run.model,
            },
        )
    record_rows(len(train) + len(SCENARIOS) * len(PERIODS) * len(partitions["test"]))


def scoring_view(
    frame: pd.DataFrame, model, categories: list[str], model_version: str
) -> pd.DataFrame:
    view = frame[list(FEATURES)].copy()
    view[SCORE] = predict_default(model, view, model_version=model_version)
    # Evidently needs native numeric dtypes to build the summary visualizations.
    view = view.astype(dict.fromkeys(NUMERIC_FEATURES, "float64"))
    if TARGET in categories:
        view[TARGET] = frame[TARGET].map({0: "inadimplente", 1: "pago"})
    return view


def operational_review(comparison: dict, pr_auc_drop: float, policy: dict) -> dict:
    if policy["review_reference"] is None:
        return {"status": "pending_review"}
    signals = []
    for name, test in comparison["tests"].items():
        p_value = test.get("holm_p_value")
        if p_value is None or p_value > policy["adjusted_p_maximum"]:
            continue
        if "psi" not in test or test["psi"] >= policy["psi_minimum"]:
            signals.append(name)
    return {
        "status": "reviewed_configuration_offline",
        "matching_columns": signals,
        "pr_auc_drop": pr_auc_drop,
        "pr_auc_drop_matches": pr_auc_drop >= policy["pr_auc_drop_minimum"],
    }


def render_evidently_report(current: Dataset, reference: Dataset, categories: list[str]) -> str:
    # Use the reviewed project tests for signals and Evidently for distribution plots.
    metrics = [
        RowCount(tests=[]),
        *(MeanValue(column=name, tests=[]) for name in NUMERIC_FEATURES),
        *(UniqueValueCount(column=name, tests=[]) for name in categories),
    ]
    report = Report(metrics).run(current, reference).get_html_str(as_iframe=False)
    identifiers = {}
    # Evidently generates dashboard and widget IDs on every render. Keep each reference
    # to the same widget consistent without changing the shared renderer's random state.
    return EVIDENTLY_ID.sub(
        lambda match: identifiers.setdefault(match[0], f"evidently_{len(identifiers)}"), report
    )


def generate_reports(run: DriftRun) -> None:
    partitions = run.baseline.partitions()
    model = run.baseline.models()["logistic"]
    for scenario in SCENARIOS:
        scores = run.load(f"{scenario}/scores.json")
        if scores["model"] != run.model:
            raise PipelineError("Drift scores refer to a different model artifact")
        categories = list(CATEGORICAL_FEATURES)
        if scenario == "concept":
            categories.append(TARGET)
        reference = scoring_view(partitions["train"], model, categories, run.model)
        views = {}
        for period, manifest, snapshot in verified_snapshots(run, partitions["test"], scenario):
            result = scores["results"][period]
            if any(result[key] != manifest[key] for key in ("snapshot_sha256", "label_origin")):
                raise PipelineError(
                    f"Drift scores refer to a different snapshot ({scenario}/{period})"
                )
            views[period] = scoring_view(snapshot, model, categories, run.model)

        references = {"train": reference, "T0": views["T0"]}
        comparisons = {
            period: {
                label: compare(ref, view, categories, run.config, paired=label == "T0")
                for label, ref in references.items()
            }
            for period, view in views.items()
        }
        files = {}
        check_counts = Counter()
        # Score distributions appear as fixed-bin counts in the summary without passing
        # individual scores to Evidently's plots.
        definition = DataDefinition(
            numerical_columns=list(NUMERIC_FEATURES), categorical_columns=categories
        )
        plot_columns = [*NUMERIC_FEATURES, *categories]
        plot_references = {
            label: Dataset.from_pandas(ref[plot_columns], data_definition=definition)
            for label, ref in references.items()
        }
        origin_auc = scores["results"]["T0"]["evaluation"]["metrics"]["pr_auc"]
        for period in PERIODS[1:]:
            current = Dataset.from_pandas(views[period][plot_columns], data_definition=definition)
            for label, plot_reference in plot_references.items():
                comparison = comparisons[period][label]
                comparison["operational_review"] = operational_review(
                    comparison,
                    origin_auc - scores["results"][period]["evaluation"]["metrics"]["pr_auc"],
                    run.config["operational_thresholds"],
                )
                review = comparison["operational_review"]
                if review.get("matching_columns") or review.get("pr_auc_drop_matches"):
                    check_counts["reviewed_signal"] += 1
                elif any(test.get("exploratory_signal") for test in comparison["tests"].values()):
                    check_counts["exploratory_signal"] += 1
                else:
                    check_counts["stable"] += 1
                history = {p: comparisons[p][label] for p in PERIODS}
                banner = report_summary(run, scenario, period, label, history, scores)
                html, count = re.subn(
                    r"(<body\b[^>]*>)",
                    lambda match, banner=banner: match[0] + banner,
                    render_evidently_report(current, plot_reference, categories),
                    count=1,
                    flags=re.IGNORECASE,
                )
                if count != 1:
                    raise PipelineError("Evidently did not render a standalone report")
                name = f"{scenario}/html/{period}-vs-{label}.html"
                content = html.encode("utf-8")
                write_bytes(run.output / name, content)
                files[name] = sha256(content)
        run.save(
            f"{scenario}/tests.json",
            {
                "model": run.model,
                "comparisons": comparisons,
                "injected_columns": list(INJECTED[scenario]),
                "statistics": {
                    "psi": PSI_METHOD,
                    "multiplicity": "Holm across available tests in each scenario, period and reference comparison",
                    "independent_ks_limit": "Asymptotic approximation for independent samples, including columns with ties",
                    "paired_null": "Exchangeability within each holdout pair",
                },
                "limitations": [
                    LIMITATION,
                    "Sinais exploratórios em dados simulados",
                    "A amostra de treino é uma referência ajustada",
                ],
                "reports_sha256": files,
            },
        )
        trend = {
            period: {
                "default_prevalence": result["default_prevalence"],
                "unemployed_fraction": result["unemployed_fraction"],
                "pr_auc": result["evaluation"]["metrics"]["pr_auc"],
                "income_psi_max": max(
                    comparisons[period]["T0"]["tests"][name]["psi"] for name in INCOMES
                ),
            }
            for period, result in scores["results"].items()
        }
        record_drift(scenario, check_counts, trend=trend)


def display(value) -> str:
    return f"{value:.4g}" if isinstance(value, (int, float)) else "—"


def report_summary(
    run: DriftRun, scenario: str, period: str, label: str, history: dict, scores: dict
) -> str:
    def row(*cells) -> str:
        return "<tr>" + "".join(f"<td>{escape(str(cell))}</td>" for cell in cells) + "</tr>"

    comparison = history[period]
    test_rows = [
        row(
            "Coluna",
            "Método",
            "Estatística",
            "PSI",
            "V de Cramér",
            "p bruto",
            "p Holm",
            "Sinal exploratório",
        )
    ]
    statistical_trend = [row("Coluna", "Medida", *PERIODS)]
    for name, test in comparison["tests"].items():
        test_rows.append(
            row(
                name,
                test["method"],
                display(test["statistic"]),
                display(test.get("psi")),
                display(test.get("cramers_v")),
                display(test["p_value"]),
                display(test.get("holm_p_value")),
                "sim"
                if test.get("exploratory_signal")
                else (test.get("unavailable", "—") if test["p_value"] is None else "não"),
            )
        )
        for measure, title in (("statistic", test["method"]), ("psi", "PSI")):
            if measure in test:
                statistical_trend.append(
                    row(
                        name,
                        title,
                        *(display(history[p]["tests"][name].get(measure)) for p in PERIODS),
                    )
                )

    results = scores["results"]
    trend = [row("Indicador", *PERIODS)]
    trend.append(row("Origem dos rótulos", *(results[p]["label_origin"] for p in PERIODS)))
    trend.append(
        row(
            "Prevalência de inadimplência",
            *(f"{results[p]['default_prevalence']:.2%}" for p in PERIODS),
        )
    )
    trend.append(
        row(
            "Fração de desempregados",
            *(f"{results[p]['unemployed_fraction']:.2%}" for p in PERIODS),
        )
    )
    for name in INCOMES:
        trend.append(
            row(f"Média de {name}", *(display(results[p]["income_means"][name]) for p in PERIODS))
        )
    for name in results["T0"]["evaluation"]["metrics"]:
        trend.append(
            row(name, *(display(results[p]["evaluation"]["metrics"][name]) for p in PERIODS))
        )
    trend.append(
        row(
            "Histograma de P(default), 10 faixas de 0 a 1",
            *(results[p]["score_histogram"]["counts"] for p in PERIODS),
        )
    )
    review_status = comparison["operational_review"]["status"]
    levels = [value / 100 for value in run.config[f"{scenario}_basis_points"]]
    if scenario == "data":
        intensities = (
            f"Em T1 e T2, as rendas aumentam {levels[0]:g}% e {levels[1]:g}% e o desemprego "
            f"aumenta {levels[0]:g} e {levels[1]:g} pontos percentuais."
        )
    else:
        intensities = (
            f"Em T1 e T2, a inadimplência aumenta {levels[0]:g} e {levels[1]:g} pontos percentuais."
        )
    return (
        '<section lang="pt-BR" style="font:15px system-ui;padding:24px;overflow:auto">'
        f"<h1>{'Data' if scenario == 'data' else 'Concept'} Drift · {period} vs {label}</h1>"
        f"<p>{LIMITATION} Colunas alteradas pelo experimento: {', '.join(INJECTED[scenario])}.</p>"
        f"<p>Execução <code>{run.execution}</code> · seed {run.config['seed']} · "
        f"{comparison['reference_rows']} registros de referência e {comparison['current_rows']} comparados.</p>"
        "<details><summary>Linhagem e parâmetros</summary>"
        f"<p>Fonte <code>{run.lineage['source']['sha256']}</code><br>"
        f"Código <code>{run.lineage['code']['training_source_sha256']}</code><br>"
        f"Split <code>{run.lineage['split_sha256']}</code><br>"
        f"Modelo <code>{run.model}</code></p>"
        f"<p>{intensities} "
        f"Teste pareado com {run.config['paired_resamples']} permutações por comparação.</p></details>"
        f"<p>Holm sobre {comparison['tested_columns']} testes nesta comparação, "
        f"α exploratório de {run.config['exploratory_alpha']}. Política operacional: {review_status}.</p>"
        f"<h2>Comparação estatística</h2><table border=1>{''.join(test_rows)}</table>"
        "<p>O PSI usa decis únicos da referência, faixas externas abertas e suavização de 0,5 "
        "por faixa. Para referência constante, as faixas separam valores abaixo, iguais e acima. "
        "O arquivo tests.json inclui os limites e as contagens de cada comparação.</p>"
        f"<h2>Tendência das estatísticas por coluna</h2><table border=1>{''.join(statistical_trend)}</table>"
        f"<h2>Tendência T0–T1–T2</h2><table border=1>{''.join(trend)}</table>"
        "<p>Rótulos synthetic_unobserved foram alterados pelo experimento. As métricas usam o limiar diagnóstico do baseline.</p>"
        "<h2>Distribuições comparadas no Evidently</h2></section>"
    )
