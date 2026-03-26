#!/usr/bin/env python3
"""Reproducible SLA breach modeling pipeline on the UCI incident dataset."""

from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import binomtest, chi2_contingency
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


RANDOM_STATE = 42
DATA_URL = (
    "https://archive.ics.uci.edu/static/public/498/"
    "incident+management+process+enriched+event+log.zip"
)


def ensure_dirs() -> None:
    for path in [
        Path("data/raw"),
        Path("data/processed"),
        Path("outputs/metrics"),
        Path("outputs/figures"),
    ]:
        path.mkdir(parents=True, exist_ok=True)


def download_dataset_if_needed() -> Path:
    raw_csv = Path("data/raw/incident_event_log.csv")
    if raw_csv.exists():
        return raw_csv

    zip_path = Path("data/raw/uci_incident_log.zip")
    print("Downloading dataset from UCI...")
    import urllib.request

    urllib.request.urlretrieve(DATA_URL, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall("data/raw")
    return raw_csv


def parse_bool(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map({"true": 1, "false": 0})
        .astype("float")
    )


def build_incident_level_table(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()
    df["sys_updated_at_dt"] = pd.to_datetime(
        df["sys_updated_at"], errors="coerce", dayfirst=True
    )
    df["opened_at_dt"] = pd.to_datetime(df["opened_at"], errors="coerce", dayfirst=True)
    df["made_sla_num"] = parse_bool(df["made_sla"])

    df = df.sort_values(["number", "sys_updated_at_dt"])
    first_event = df.groupby("number", as_index=False).first()
    last_event = df.groupby("number", as_index=False).last()[["number", "made_sla_num"]]

    incident_df = first_event.merge(
        last_event.rename(columns={"made_sla_num": "made_sla_final"}),
        on="number",
        how="left",
    )
    incident_df["breached_sla"] = (incident_df["made_sla_final"] == 0).astype(int)
    incident_df["opened_hour"] = incident_df["opened_at_dt"].dt.hour
    incident_df["opened_day_of_week"] = incident_df["opened_at_dt"].dt.dayofweek
    incident_df["opened_month"] = incident_df["opened_at_dt"].dt.month
    incident_df["opened_is_weekend"] = (
        incident_df["opened_day_of_week"].isin([5, 6]).astype(int)
    )
    return incident_df


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    n_bootstrap: int = 1000,
) -> Dict[str, List[float]]:
    rng = np.random.default_rng(RANDOM_STATE)
    f1_scores: List[float] = []
    auc_scores: List[float] = []
    n = y_true.shape[0]

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        yt = y_true[idx]
        yp = y_pred[idx]
        pr = y_prob[idx]
        f1_scores.append(f1_score(yt, yp, zero_division=0))
        # ROC-AUC is undefined if only one class is present in the sample.
        if np.unique(yt).shape[0] > 1:
            auc_scores.append(roc_auc_score(yt, pr))

    return {
        "f1_ci95": [float(np.percentile(f1_scores, 2.5)), float(np.percentile(f1_scores, 97.5))],
        "roc_auc_ci95": [
            float(np.percentile(auc_scores, 2.5)),
            float(np.percentile(auc_scores, 97.5)),
        ],
    }


def mcnemar_exact_test(
    y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray
) -> Dict[str, float]:
    a_correct = pred_a == y_true
    b_correct = pred_b == y_true
    n01 = int(np.sum(a_correct & ~b_correct))
    n10 = int(np.sum(~a_correct & b_correct))
    n = n01 + n10

    if n == 0:
        return {"n01": 0, "n10": 0, "p_value": 1.0}

    p_value = binomtest(min(n01, n10), n=n, p=0.5, alternative="two-sided").pvalue
    return {"n01": n01, "n10": n10, "p_value": float(p_value)}


def evaluate_model(
    name: str, model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    pred = model.predict(x_test)
    prob = model.predict_proba(x_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()

    metrics = {
        "model": name,
        "accuracy": float(accuracy_score(y_test, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, prob)),
        "pr_auc": float(average_precision_score(y_test, prob)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    return metrics, pred, prob


def save_roc_curves(
    curves: Dict[str, Tuple[np.ndarray, np.ndarray]], output_path: Path
) -> None:
    plt.figure(figsize=(8, 6))
    for name, (fpr, tpr) in curves.items():
        plt.plot(fpr, tpr, label=name)
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves - SLA Breach Prediction")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def write_markdown_report(
    dataset_summary: Dict[str, object],
    results_df: pd.DataFrame,
    best_summary: Dict[str, object],
    significance: Dict[str, object],
    output_path: Path,
) -> None:
    lines: List[str] = []
    lines.append("# SLA Breach Modeling Report")
    lines.append("")
    lines.append("## Dataset")
    lines.append(
        f"- Source rows (events): {dataset_summary['source_rows']:,}"
    )
    lines.append(
        f"- Incident-level rows used for modeling: {dataset_summary['incident_count']:,}"
    )
    lines.append(f"- Incident-level SLA breach rate: {dataset_summary['breach_rate']:.4f}")
    lines.append("")
    lines.append("### Breach rate by priority")
    for priority, rate in dataset_summary["breach_rate_by_priority"].items():
        lines.append(f"- {priority}: {rate:.4f}")
    lines.append("")
    lines.append("## Model comparison (holdout test)")
    lines.append("")
    lines.append(results_df.to_markdown(index=False))
    lines.append("")
    lines.append("## Best model summary")
    lines.append(f"- Best model: {best_summary['best_model']}")
    lines.append(f"- CV F1 mean: {best_summary['cv_f1_mean']:.4f}")
    lines.append(f"- CV F1 std: {best_summary['cv_f1_std']:.4f}")
    lines.append(
        f"- Bootstrap F1 95% CI: {best_summary['bootstrap_intervals']['f1_ci95'][0]:.4f} to "
        f"{best_summary['bootstrap_intervals']['f1_ci95'][1]:.4f}"
    )
    lines.append(
        f"- Bootstrap ROC-AUC 95% CI: {best_summary['bootstrap_intervals']['roc_auc_ci95'][0]:.4f} to "
        f"{best_summary['bootstrap_intervals']['roc_auc_ci95'][1]:.4f}"
    )
    lines.append("")
    lines.append("## Statistical tests")
    lines.append(
        f"- McNemar (best model vs logistic baseline) p-value: "
        f"{significance['mcnemar_best_vs_logreg']['p_value']:.3e}"
    )
    lines.append(
        f"- Chi-square (priority vs breach) p-value: "
        f"{significance['chi_square_priority_vs_breach']['p_value']:.3e}"
    )
    lines.append(
        f"- Cramer's V (priority vs breach): "
        f"{significance['chi_square_priority_vs_breach']['cramers_v']:.4f}"
    )
    lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def build_preprocessor(
    numeric_features: List[str], categorical_features: List[str]
) -> ColumnTransformer:
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=25,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, numeric_features),
            ("cat", cat_pipe, categorical_features),
        ]
    )


def main() -> None:
    ensure_dirs()
    csv_path = download_dataset_if_needed()
    raw_df = pd.read_csv(csv_path)

    incident_df = build_incident_level_table(raw_df)
    incident_df.to_csv("data/processed/incident_level_snapshot.csv", index=False)

    categorical_features = [
        "incident_state",
        "contact_type",
        "location",
        "category",
        "subcategory",
        "u_symptom",
        "impact",
        "urgency",
        "priority",
        "assignment_group",
        "knowledge",
        "u_priority_confirmation",
        "notify",
    ]
    numeric_features = [
        "reassignment_count",
        "reopen_count",
        "sys_mod_count",
        "opened_hour",
        "opened_day_of_week",
        "opened_month",
        "opened_is_weekend",
    ]

    all_features = categorical_features + numeric_features
    model_df = incident_df[all_features + ["breached_sla"]].copy()

    # Keep unknown values explicit for categorical columns.
    for col in categorical_features:
        model_df[col] = model_df[col].astype("string").fillna("UNKNOWN")

    for col in numeric_features:
        model_df[col] = pd.to_numeric(model_df[col], errors="coerce")

    x = model_df[all_features]
    y = model_df["breached_sla"].astype(int)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    preprocessor = build_preprocessor(numeric_features, categorical_features)

    neg = int((y_train == 0).sum())
    pos = int((y_train == 1).sum())
    scale_pos_weight = neg / pos if pos > 0 else 1.0

    dummy = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", DummyClassifier(strategy="most_frequent")),
        ]
    )
    logreg = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                LogisticRegression(
                    max_iter=5000,
                    solver="saga",
                    tol=1e-3,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    rf_pipe = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestClassifier(
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    class_weight="balanced_subsample",
                ),
            ),
        ]
    )
    xgb_pipe = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="logloss",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    tree_method="hist",
                    scale_pos_weight=scale_pos_weight,
                ),
            ),
        ]
    )

    print("Fitting benchmark models (Dummy, Logistic Regression)...")
    dummy.fit(x_train, y_train)
    logreg.fit(x_train, y_train)

    print("Hyperparameter tuning (Random Forest)...")
    rf_search = RandomizedSearchCV(
        estimator=rf_pipe,
        param_distributions={
            "model__n_estimators": [200, 300, 500, 700],
            "model__max_depth": [None, 8, 12, 20, 30],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": ["sqrt", 0.5, 0.8],
        },
        n_iter=12,
        scoring="f1",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=-1,
        random_state=RANDOM_STATE,
        refit=True,
        verbose=1,
    )
    rf_search.fit(x_train, y_train)

    print("Hyperparameter tuning (XGBoost)...")
    xgb_search = RandomizedSearchCV(
        estimator=xgb_pipe,
        param_distributions={
            "model__n_estimators": [200, 300, 500],
            "model__max_depth": [3, 4, 6, 8],
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__subsample": [0.7, 0.85, 1.0],
            "model__colsample_bytree": [0.7, 0.85, 1.0],
            "model__min_child_weight": [1, 3, 5, 10],
            "model__gamma": [0, 0.1, 0.3],
        },
        n_iter=14,
        scoring="f1",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=-1,
        random_state=RANDOM_STATE,
        refit=True,
        verbose=1,
    )
    xgb_search.fit(x_train, y_train)

    best_rf = rf_search.best_estimator_
    best_xgb = xgb_search.best_estimator_

    print("Evaluating all models on holdout test split...")
    model_results = []
    predictions: Dict[str, np.ndarray] = {}
    probabilities: Dict[str, np.ndarray] = {}
    roc_curves: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for name, model in [
        ("DummyMostFrequent", dummy),
        ("LogisticRegressionBalanced", logreg),
        ("RandomForestTuned", best_rf),
        ("XGBoostTuned", best_xgb),
    ]:
        metrics, pred, prob = evaluate_model(name, model, x_test, y_test)
        model_results.append(metrics)
        predictions[name] = pred
        probabilities[name] = prob
        fpr, tpr, _ = roc_curve(y_test, prob)
        roc_curves[name] = (fpr, tpr)

    results_df = pd.DataFrame(model_results).sort_values(
        by=["f1", "roc_auc"], ascending=False
    )
    results_df.to_csv("outputs/metrics/model_comparison.csv", index=False)
    save_roc_curves(roc_curves, Path("outputs/figures/roc_curves.png"))

    best_name = results_df.iloc[0]["model"]
    best_model = {
        "DummyMostFrequent": dummy,
        "LogisticRegressionBalanced": logreg,
        "RandomForestTuned": best_rf,
        "XGBoostTuned": best_xgb,
    }[best_name]

    cv_f1 = cross_val_score(
        best_model,
        x_train,
        y_train,
        scoring="f1",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=-1,
    )

    best_row = results_df.iloc[0].to_dict()
    best_pred = predictions[best_name]
    best_prob = probabilities[best_name]
    ci = bootstrap_ci(y_test.to_numpy(), best_pred, best_prob, n_bootstrap=1000)

    best_summary = {
        "best_model": best_name,
        "test_metrics": {k: float(v) if isinstance(v, (int, float, np.floating)) else v for k, v in best_row.items()},
        "cv_f1_scores_5fold": [float(x) for x in cv_f1],
        "cv_f1_mean": float(np.mean(cv_f1)),
        "cv_f1_std": float(np.std(cv_f1)),
        "bootstrap_intervals": ci,
        "best_params": (
            rf_search.best_params_
            if best_name == "RandomForestTuned"
            else xgb_search.best_params_
            if best_name == "XGBoostTuned"
            else {}
        ),
    }
    Path("outputs/metrics/best_model_summary.json").write_text(
        json.dumps(best_summary, indent=2),
        encoding="utf-8",
    )

    # Significance tests:
    # 1) model-vs-model error comparison (best model vs logistic regression baseline)
    # 2) association of priority and breach outcome (chi-square)
    mcnemar = mcnemar_exact_test(
        y_test.to_numpy(),
        predictions[best_name],
        predictions["LogisticRegressionBalanced"],
    )

    priority_table = pd.crosstab(
        incident_df["priority"].astype("string").fillna("UNKNOWN"),
        incident_df["breached_sla"],
    )
    chi2, chi2_p, dof, _ = chi2_contingency(priority_table)
    n = priority_table.to_numpy().sum()
    min_dim = min(priority_table.shape) - 1
    cramers_v = math.sqrt((chi2 / n) / min_dim) if min_dim > 0 else 0.0

    significance = {
        "mcnemar_best_vs_logreg": mcnemar,
        "chi_square_priority_vs_breach": {
            "chi2": float(chi2),
            "p_value": float(chi2_p),
            "dof": int(dof),
            "cramers_v": float(cramers_v),
        },
    }
    Path("outputs/metrics/significance_tests.json").write_text(
        json.dumps(significance, indent=2),
        encoding="utf-8",
    )

    # Explainability via permutation importance on holdout set.
    perm = permutation_importance(
        best_model,
        x_test,
        y_test,
        scoring="f1",
        n_repeats=12,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    perm_df = pd.DataFrame(
        {
            "feature": all_features,
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    perm_df.to_csv("outputs/metrics/permutation_importance.csv", index=False)

    plt.figure(figsize=(10, 6))
    top_perm = perm_df.head(15).sort_values("importance_mean", ascending=True)
    sns.barplot(data=top_perm, x="importance_mean", y="feature", orient="h")
    plt.title("Top 15 Permutation Importances (F1 impact)")
    plt.xlabel("Mean importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig("outputs/figures/permutation_importance_top15.png", dpi=200)
    plt.close()

    # Optional one-hot-level feature importances for tree models.
    if best_name in {"RandomForestTuned", "XGBoostTuned"}:
        preprocessor = best_model.named_steps["preprocessor"]
        model = best_model.named_steps["model"]
        feature_names = preprocessor.get_feature_names_out()
        onehot_importance_df = pd.DataFrame(
            {
                "feature": feature_names,
                "importance": model.feature_importances_,
            }
        ).sort_values("importance", ascending=False)
        onehot_importance_df.to_csv(
            "outputs/metrics/tree_feature_importance_onehot.csv", index=False
        )

    # Basic descriptive summaries for thesis writing.
    priority_breakdown = (
        incident_df.groupby("priority", dropna=False)["breached_sla"]
        .agg(["count", "mean"])
        .reset_index()
        .rename(columns={"count": "incidents", "mean": "breach_rate"})
        .sort_values("breach_rate", ascending=False)
    )
    priority_breakdown.to_csv(
        "outputs/metrics/breach_rate_by_priority.csv", index=False
    )

    contact_breakdown = (
        incident_df.groupby("contact_type", dropna=False)["breached_sla"]
        .agg(["count", "mean"])
        .reset_index()
        .rename(columns={"count": "incidents", "mean": "breach_rate"})
        .sort_values("breach_rate", ascending=False)
    )
    contact_breakdown.to_csv(
        "outputs/metrics/breach_rate_by_contact_type.csv", index=False
    )

    category_breakdown = (
        incident_df.groupby("category", dropna=False)["breached_sla"]
        .agg(["count", "mean"])
        .reset_index()
        .rename(columns={"count": "incidents", "mean": "breach_rate"})
    )
    category_breakdown = category_breakdown[category_breakdown["incidents"] >= 100]
    category_breakdown = category_breakdown.sort_values("breach_rate", ascending=False)
    category_breakdown.to_csv(
        "outputs/metrics/breach_rate_by_category_min100.csv", index=False
    )

    summary = {
        "source_rows": int(raw_df.shape[0]),
        "source_columns": int(raw_df.shape[1]),
        "incident_count": int(incident_df["number"].nunique()),
        "breach_rate": float(incident_df["breached_sla"].mean()),
        "breach_rate_by_priority": incident_df.groupby("priority")["breached_sla"]
        .mean()
        .sort_values(ascending=False)
        .to_dict(),
    }
    Path("outputs/metrics/dataset_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    write_markdown_report(
        dataset_summary=summary,
        results_df=results_df,
        best_summary=best_summary,
        significance=significance,
        output_path=Path("outputs/metrics/modeling_report.md"),
    )

    print("\nPipeline complete. Outputs written to:")
    print("- data/processed/incident_level_snapshot.csv")
    print("- outputs/metrics/*.csv, *.json")
    print("- outputs/figures/*.png")


if __name__ == "__main__":
    main()
