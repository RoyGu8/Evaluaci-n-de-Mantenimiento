"""Script de análisis exploratorio, preparación de datos, entrenamiento y evaluación del modelo.

Metodología: CRISP-ML(Q)
Dataset: AI4I 2020 Predictive Maintenance Dataset (10.000 registros, 14 columnas)
Algoritmo: RandomForestClassifier dentro de un Pipeline de Scikit-learn
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "ai4i2020.csv"
MODEL_PATH = BASE_DIR / "modelo_fallas.pkl"
ASSETS_DIR = BASE_DIR / "assets"
RESULTS_PATH = ASSETS_DIR / "resultados_modelo.json"

FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
TARGET = "Machine failure"
EXCLUDED_COLUMNS = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]

RANDOM_STATE = 42
TEST_SIZE = 0.20

MODEL_PARAMS = {
    "n_estimators": 300,
    "class_weight": "balanced",
    "min_samples_leaf": 2,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}


def configure_plots() -> None:
    """Configura un estilo limpio y consistente para las gráficas guardadas."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 140
    plt.rcParams["axes.titlesize"] = 12
    plt.rcParams["axes.titleweight"] = "bold"


def generate_eda_plots(df: pd.DataFrame) -> None:
    """Genera y guarda los gráficos del análisis exploratorio de datos (EDA)."""
    # 1. Distribución de fallas y tasa por tipo de producto
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

    counts = df[TARGET].value_counts().sort_index()
    labels = ["0 · Operación normal", "1 · Falla mecánica"]
    colors = ["#10B981", "#EF4444"]
    bars = axes[0].bar(labels, counts.values, color=colors, width=0.55)
    axes[0].set_title("Distribución de la variable objetivo (Machine failure)")
    axes[0].set_ylabel("Cantidad de registros")
    axes[0].set_ylim(0, counts.max() * 1.15)
    for bar, val in zip(bars, counts.values):
        pct = val / len(df) * 100
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + 180,
            f"{val:,}\n({pct:.2f}%)".replace(",", "."),
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    type_order = ["L", "M", "H"]
    type_rates = df.groupby("Type")[TARGET].mean().reindex(type_order) * 100
    type_counts = df["Type"].value_counts().reindex(type_order)
    bars2 = axes[1].bar(type_order, type_rates.values, color=["#1D4ED8", "#0284C7", "#0EA5E9"], width=0.5)
    axes[1].set_title("Tasa de falla (%) según tipo de producto (Type)")
    axes[1].set_xlabel("Tipo de producto")
    axes[1].set_ylabel("Porcentaje de fallas (%)")
    axes[1].set_ylim(0, type_rates.max() * 1.28)
    for bar, rate, n_reg in zip(bars2, type_rates.values, type_counts.values):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            rate + 0.12,
            f"{rate:.2f}%\n(n={n_reg:,})".replace(",", "."),
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "eda_distribucion_fallas.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Distribución de los 5 sensores numéricos según falla
    fig, axes = plt.subplots(1, 5, figsize=(16, 4.3))
    short_titles = [
        "Temp. aire [K]",
        "Temp. proceso [K]",
        "Velocidad [rpm]",
        "Torque [Nm]",
        "Desgaste [min]",
    ]
    for ax, col, title in zip(axes, NUMERIC_FEATURES, short_titles):
        sns.boxplot(
            data=df,
            x=TARGET,
            y=col,
            hue=TARGET,
            palette={0: "#93C5FD", 1: "#FCA5A5"},
            legend=False,
            ax=ax,
        )
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("Falla (0 / 1)")
        ax.set_ylabel("")
    fig.suptitle("Comparación de variables operativas según ocurrencia de falla", fontsize=13, fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "eda_sensores_por_falla.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Matriz de correlación entre variables numéricas y objetivo
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    corr_cols = NUMERIC_FEATURES + [TARGET]
    corr_matrix = df[corr_cols].corr()
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Correlación de Pearson (Variables numéricas y Machine failure)")
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "eda_correlacion.png", bbox_inches="tight")
    plt.close(fig)


def generate_evaluation_plots(
    y_test: pd.Series,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    cm: np.ndarray,
    feature_importances: list[dict[str, float | str]],
    cv_comparison: dict[str, dict[str, float]],
) -> None:
    """Genera y guarda los gráficos de evaluación real sobre el conjunto de prueba."""
    # 1. Matriz de confusión
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Pred: 0 (Normal)", "Pred: 1 (Falla)"],
        yticklabels=["Real: 0 (Normal)", "Real: 1 (Falla)"],
        annot_kws={"size": 13, "weight": "bold"},
        ax=ax,
    )
    ax.set_title("Matriz de Confusión (Conjunto de Prueba · 20 %)")
    ax.set_ylabel("Clase Real")
    ax.set_xlabel("Clase Predicha")
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "matriz_confusion.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Comparación CV (Desbalanceado vs Balanceado) y Métricas en Test
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    metric_names = ["Accuracy", "Precision (1)", "Recall (1)", "F1-score (1)"]
    base_vals = [
        cv_comparison["baseline_unbalanced"]["accuracy"],
        cv_comparison["baseline_unbalanced"]["precision"],
        cv_comparison["baseline_unbalanced"]["recall"],
        cv_comparison["baseline_unbalanced"]["f1"],
    ]
    bal_vals = [
        cv_comparison["balanced_final"]["accuracy"],
        cv_comparison["balanced_final"]["precision"],
        cv_comparison["balanced_final"]["recall"],
        cv_comparison["balanced_final"]["f1"],
    ]

    x = np.arange(len(metric_names))
    width = 0.36
    b1 = axes[0].bar(x - width / 2, base_vals, width, label="RF sin balanceo (baseline)", color="#94A3B8")
    b2 = axes[0].bar(x + width / 2, bal_vals, width, label="RF balanceado (elegido)", color="#1D4ED8")
    axes[0].set_title("Impacto de class_weight='balanced' (CV 5-fold en Train)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metric_names, rotation=12)
    axes[0].set_ylim(0, 1.12)
    axes[0].legend(loc="lower right", fontsize=8.5)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=8)

    test_vals = [
        accuracy_score(y_test, y_pred),
        precision_score(y_test, y_pred, pos_label=1, zero_division=0),
        recall_score(y_test, y_pred, pos_label=1, zero_division=0),
        f1_score(y_test, y_pred, pos_label=1, zero_division=0),
    ]
    bars_t = axes[1].bar(metric_names, test_vals, color=["#0F172A", "#0284C7", "#DC2626", "#059669"], width=0.52)
    axes[1].set_title("Métricas reales en Prueba (2.000 registros)")
    axes[1].set_xticks(range(len(metric_names)))
    axes[1].set_xticklabels(metric_names, rotation=12)
    axes[1].set_ylim(0, 1.12)
    for bar, val in zip(bars_t, test_vals):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.02, f"{val:.2%}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "metricas_evaluacion.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Importancia de variables
    imp_df = pd.DataFrame(feature_importances).sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    bars_i = ax.barh(imp_df["feature"], imp_df["importance"], color="#1D4ED8")
    ax.set_title("Importancia de variables en el Random Forest entrenado")
    ax.set_xlabel("Importancia relativa (reducción de impureza Gini)")
    ax.set_xlim(0, imp_df["importance"].max() * 1.18)
    for bar, val in zip(bars_i, imp_df["importance"]):
        ax.text(val + 0.005, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "importancia_variables.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Curvas ROC y Precision-Recall
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = roc_auc_score(y_test, y_proba)
    prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    axes[0].plot(fpr, tpr, color="#1D4ED8", lw=2.2, label=f"ROC-AUC = {roc_auc:.4f}")
    axes[0].plot([0, 1], [0, 1], color="#94A3B8", lw=1.2, linestyle="--", label="Azar (0.50)")
    axes[0].set_title("Curva ROC (Conjunto de Prueba)")
    axes[0].set_xlabel("Tasa de Falsos Positivos (FPR)")
    axes[0].set_ylabel("Tasa de Verdaderos Positivos (Recall)")
    axes[0].legend(loc="lower right")

    axes[1].plot(rec_curve, prec_curve, color="#059669", lw=2.2, label=f"PR-AUC = {pr_auc:.4f}")
    baseline_pr = float(y_test.mean())
    axes[1].axhline(baseline_pr, color="#94A3B8", lw=1.2, linestyle="--", label=f"Línea base ({baseline_pr:.3f})")
    axes[1].set_title("Curva Precision-Recall (Clase Falla = 1)")
    axes[1].set_xlabel("Recall (Sensibilidad)")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left")

    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "curvas_roc_pr.png", bbox_inches="tight")
    plt.close(fig)


def select_verified_test_cases(
    df_full: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_loaded: Pipeline,
) -> list[dict]:
    """Selecciona 3 casos reales del conjunto de prueba y verifica sus predicciones con el modelo .pkl."""
    test_eval = X_test.copy()
    test_eval["actual_failure"] = y_test.values
    test_eval["pred_class"] = model_loaded.predict(X_test)
    test_eval["pred_proba"] = model_loaded.predict_proba(X_test)[:, 1]
    test_eval["UDI"] = df_full.loc[X_test.index, "UDI"].values
    test_eval["Product ID"] = df_full.loc[X_test.index, "Product ID"].values

    # Caso 1: Operación normal (real=0, pred=0, probabilidad baja, tipo M)
    normal_candidates = test_eval[
        (test_eval["actual_failure"] == 0)
        & (test_eval["pred_class"] == 0)
        & (test_eval["Type"] == "M")
        & (test_eval["pred_proba"] < 0.05)
    ]
    case_normal = normal_candidates.iloc[0]

    # Caso 2: Falla clara detectada (real=1, pred=1, probabilidad alta, tipo L)
    failure_candidates = test_eval[
        (test_eval["actual_failure"] == 1)
        & (test_eval["pred_class"] == 1)
        & (test_eval["Type"] == "L")
        & (test_eval["pred_proba"] >= 0.75)
    ].sort_values("pred_proba", ascending=False)
    case_failure_clear = failure_candidates.iloc[0]

    # Caso 3: Caso de falla en producto tipo M o H (o falla con perfil moderado/distinto)
    other_failure = test_eval[
        (test_eval["actual_failure"] == 1)
        & (test_eval["pred_class"] == 1)
        & (test_eval["Type"].isin(["M", "H"]))
    ].sort_values("pred_proba", ascending=True)
    if len(other_failure) > 0:
        case_third = other_failure.iloc[0]
    else:
        case_third = test_eval[
            (test_eval["actual_failure"] == 1)
            & (test_eval["pred_class"] == 1)
            & (test_eval["UDI"] != case_failure_clear["UDI"])
        ].iloc[0]

    cases = []
    descriptions = [
        ("Caso 1 · Operación normal (Sin falla)", "Registro real de operación estable con bajo desgaste y parámetros nominales."),
        ("Caso 2 · Falla crítica detectada", "Registro real de falla mecánica con alta exigencia operativa (tipo L)."),
        ("Caso 3 · Alerta preventiva en pieza M/H", "Registro real de falla en lote de mayor calidad con probabilidad de alerta confirmada."),
    ]

    for (title, desc), row in zip(descriptions, [case_normal, case_failure_clear, case_third]):
        diag_flags = [
            flag for flag in ["TWF", "HDF", "PWF", "OSF", "RNF"]
            if int(df_full.loc[row.name, flag]) == 1
        ]
        cases.append(
            {
                "title": title,
                "description": desc,
                "udi": int(row["UDI"]),
                "product_id": str(row["Product ID"]),
                "actual_failure": int(row["actual_failure"]),
                "actual_failure_modes": diag_flags,
                "verified_predicted_class": int(row["pred_class"]),
                "verified_failure_probability": round(float(row["pred_proba"]), 4),
                "inputs": {
                    "Type": str(row["Type"]),
                    "Air temperature [K]": float(row["Air temperature [K]"]),
                    "Process temperature [K]": float(row["Process temperature [K]"]),
                    "Rotational speed [rpm]": int(row["Rotational speed [rpm]"]),
                    "Torque [Nm]": float(row["Torque [Nm]"]),
                    "Tool wear [min]": int(row["Tool wear [min]"]),
                },
            }
        )
    return cases


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    configure_plots()

    print("=== 1. CARGA Y AUDITORÍA DEL DATASET AI4I 2020 ===")
    df = pd.read_csv(DATA_PATH)
    print(f"Dimensiones: {df.shape[0]} registros x {df.shape[1]} columnas")

    missing_by_col = {col: int(cnt) for col, cnt in df.isnull().sum().items()}
    missing_total = int(df.isnull().sum().sum())
    duplicate_rows = int(df.duplicated().sum())
    duplicate_udi = int(df["UDI"].duplicated().sum())
    duplicate_pid = int(df["Product ID"].duplicated().sum())

    print(f"Valores faltantes totales: {missing_total}")
    print(f"Filas duplicadas exactas: {duplicate_rows} | UDI duplicados: {duplicate_udi} | Product ID duplicados: {duplicate_pid}")

    target_counts = {str(k): int(v) for k, v in df[TARGET].value_counts().sort_index().items()}
    target_pct = {str(k): round(float(v / len(df) * 100), 2) for k, v in df[TARGET].value_counts().sort_index().items()}
    print(f"Distribución de {TARGET}: {target_counts} ({target_pct})")

    type_counts = {str(k): int(v) for k, v in df["Type"].value_counts().items()}
    type_failure_rates = {
        str(k): round(float(v * 100), 2) for k, v in df.groupby("Type")[TARGET].mean().items()
    }

    generate_eda_plots(df)

    print("\n=== 2. PREPARACIÓN DE VARIABLES Y DIVISIÓN 80/20 ===")
    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print(f"Entrenamiento: {len(X_train)} filas | Prueba: {len(X_test)} filas")
    print(f"Fallas en Train: {int(y_train.sum())} ({y_train.mean()*100:.2f}%) | Fallas en Test: {int(y_test.sum())} ({y_test.mean()*100:.2f}%)")

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["Type"]),
            ("num", "passthrough", NUMERIC_FEATURES),
        ]
    )

    print("\n=== 3. VALIDACIÓN CRUZADA ESTRATIFICADA EN ENTRENAMIENTO (DESBALANCE) ===")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    baseline_pipe = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1)),
        ]
    )
    final_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(**MODEL_PARAMS)),
        ]
    )

    scoring = ["accuracy", "precision", "recall", "f1"]
    cv_base = cross_validate(baseline_pipe, X_train, y_train, cv=cv, scoring=scoring)
    cv_bal = cross_validate(final_pipeline, X_train, y_train, cv=cv, scoring=scoring)

    cv_comparison = {
        "baseline_unbalanced": {
            "accuracy": round(float(cv_base["test_accuracy"].mean()), 4),
            "precision": round(float(cv_base["test_precision"].mean()), 4),
            "recall": round(float(cv_base["test_recall"].mean()), 4),
            "f1": round(float(cv_base["test_f1"].mean()), 4),
        },
        "balanced_final": {
            "accuracy": round(float(cv_bal["test_accuracy"].mean()), 4),
            "precision": round(float(cv_bal["test_precision"].mean()), 4),
            "recall": round(float(cv_bal["test_recall"].mean()), 4),
            "f1": round(float(cv_bal["test_f1"].mean()), 4),
        },
    }
    print("CV Baseline (sin balanceo):", cv_comparison["baseline_unbalanced"])
    print("CV Modelo elegido (balanceado):", cv_comparison["balanced_final"])

    print("\n=== 4. ENTRENAMIENTO FINAL Y EVALUACIÓN EN CONJUNTO DE PRUEBA ===")
    final_pipeline.fit(X_train, y_train)
    joblib.dump(final_pipeline, MODEL_PATH)
    print(f"Modelo guardado en: {MODEL_PATH}")

    # Recarga para verificar integridad del artefacto serializado
    loaded_model = joblib.load(MODEL_PATH)
    y_pred = loaded_model.predict(X_test)
    y_proba = loaded_model.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    test_metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision_failure": round(float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
        "recall_failure": round(float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
        "f1_failure": round(float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
        "precision_normal": round(float(report["0"]["precision"]), 4),
        "recall_normal": round(float(report["0"]["recall"]), 4),
        "f1_normal": round(float(report["0"]["f1-score"]), 4),
        "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
        "weighted_f1": round(float(report["weighted avg"]["f1-score"]), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "pr_auc": round(float(average_precision_score(y_test, y_proba)), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }
    print("Métricas reales en Test (20%):")
    for k, v in test_metrics.items():
        print(f"  {k}: {v}")

    # Nombres de columnas tras OneHotEncoder + passthrough
    ohe: OneHotEncoder = loaded_model.named_steps["preprocessor"].named_transformers_["cat"]
    cat_names = [str(name) for name in ohe.get_feature_names_out(["Type"])]
    encoded_feature_names = cat_names + NUMERIC_FEATURES

    rf_clf: RandomForestClassifier = loaded_model.named_steps["classifier"]
    feature_importances = [
        {"feature": name, "importance": round(float(imp), 4)}
        for name, imp in sorted(
            zip(encoded_feature_names, rf_clf.feature_importances_),
            key=lambda x: x[1],
            reverse=True,
        )
    ]

    generate_evaluation_plots(
        y_test=y_test,
        y_pred=y_pred,
        y_proba=y_proba,
        cm=cm,
        feature_importances=feature_importances,
        cv_comparison=cv_comparison,
    )

    verified_cases = select_verified_test_cases(df, X_test, y_test, loaded_model)
    print("\nCasos reales verificados para la página interactiva:")
    for c in verified_cases:
        print(
            f"  {c['title']} | UDI={c['udi']} | Real={c['actual_failure']} "
            f"| Pred={c['verified_predicted_class']} | P(falla)={c['verified_failure_probability']:.2%}"
        )

    results_payload = {
        "dataset_summary": {
            "n_rows": int(df.shape[0]),
            "n_cols": int(df.shape[1]),
            "missing_values_total": missing_total,
            "missing_by_column": missing_by_col,
            "duplicate_rows": duplicate_rows,
            "duplicate_udi": duplicate_udi,
            "duplicate_product_id": duplicate_pid,
            "target_counts": target_counts,
            "target_pct": target_pct,
            "type_counts": type_counts,
            "type_failure_rates": type_failure_rates,
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "train_failures": int(y_train.sum()),
            "test_failures": int(y_test.sum()),
        },
        "features": FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "target": TARGET,
        "excluded_columns": EXCLUDED_COLUMNS,
        "encoded_feature_names": encoded_feature_names,
        "model_params": MODEL_PARAMS,
        "cv_comparison": cv_comparison,
        "test_metrics": test_metrics,
        "feature_importances": feature_importances,
        "verified_test_cases": verified_cases,
    }

    with open(RESULTS_PATH, "w", encoding="utf-8") as fh:
        json.dump(results_payload, fh, indent=2, ensure_ascii=False)
    print(f"\nResultados reales exportados en: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
