"""Caso 2: Detección de Fraude con Tarjeta de Crédito mediante Ensambles y Stacking.

Mejoras respecto a la versión inicial:
1. `FraudFeatureTransformer` compatible con scikit-learn dentro del `Pipeline`:
   - Transforma `Amount -> log(1 + clip(Amount, 0, None))`.
   - Codifica `Time` tanto en hora lineal como en representación cíclica (`Hora_sin`, `Hora_cos`)
     para respetar la continuidad entre las 23:59 y las 00:00 en modelos lineales y de distancia (LR, KNN).
2. Optimización de umbral (`optimize_threshold_cv`) usando únicamente predicciones out-of-fold
   del conjunto de entrenamiento, soportando tanto máximo F1 como mínimo costo financiero esperado.
3. Soporte tanto para pipelines con `RandomUnderSampler` (`imblearn`) como para entrenamiento
   sobre el 100% de los datos con `class_weight='balanced'`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing import StandardScaler

from src.utils import RANDOM_STATE, resolve_dataset_path


class FraudFeatureTransformer(BaseEstimator, TransformerMixin):
    """Ingeniería de variables sin estado para transacciones financieras (`Time`, `Amount`)."""

    def __init__(self, cyclical_time: bool = True, drop_raw: bool = True) -> None:
        self.cyclical_time = cyclical_time
        self.drop_raw = drop_raw

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> FraudFeatureTransformer:
        self.feature_names_in_ = list(X.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        if "Amount" in df.columns:
            df["Log_Amount"] = np.log1p(np.clip(df["Amount"].to_numpy(dtype=float), 0.0, None))
            if self.drop_raw:
                df = df.drop(columns=["Amount"])

        if "Time" in df.columns:
            hour = (df["Time"].to_numpy(dtype=float) / 3600.0) % 24.0
            if self.cyclical_time:
                angle = 2.0 * np.pi * hour / 24.0
                df["Hora_sin"] = np.sin(angle)
                df["Hora_cos"] = np.cos(angle)
            else:
                df["Hora"] = hour
            if self.drop_raw:
                df = df.drop(columns=["Time"])

        return df


def prepare_fraud_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Elimina filas duplicadas exactas antes de particionar para evitar fuga entre Train y Test."""
    clean = df.drop_duplicates().reset_index(drop=True)
    X = clean.drop(columns=["Class"])
    y = clean["Class"].astype(int)
    return X, y


def evaluate_classifier(
    model: BaseEstimator,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
    threshold: float = 0.5,
    cost_fn: float = 120.0,
    cost_fp: float = 5.0,
) -> dict[str, object]:
    """Calcula métricas de clasificación desbalanceada (AUPRC, F1, matriz y costo bancario)."""
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

    return {
        "Modelo": model_name,
        "Umbral": round(float(threshold), 4),
        "Accuracy": float(accuracy_score(y_test, y_pred)),
        "Precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "F1": float(f1_score(y_test, y_pred, zero_division=0)),
        "AUC-ROC": float(roc_auc_score(y_test, y_prob)),
        "AUPRC": float(average_precision_score(y_test, y_prob)),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "Costo_Estimado": float(fn * cost_fn + fp * cost_fp),
    }


def optimize_threshold_cv(
    estimator: BaseEstimator,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
    criterion: str = "f1",
    cost_fn: float = 120.0,
    cost_fp: float = 5.0,
    n_jobs: int = -1,
) -> float:
    """Encuentra el umbral óptimo usando probabilidades out-of-fold del Train (sin tocar Test).

    Parámetros
    ----------
    criterion : {'f1', 'cost'}
        - 'f1': maximiza F1-score sobre la curva Precisión-Recall.
        - 'cost': minimiza el costo esperado `FN * cost_fn + FP * cost_fp`.
    """
    oof_probs = cross_val_predict(
        estimator,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=n_jobs,
    )[:, 1]

    if criterion == "f1":
        precisions, recalls, thresholds = precision_recall_curve(y_train, oof_probs)
        if len(thresholds) == 0:
            return 0.5
        f1_scores = 2.0 * precisions[:-1] * recalls[:-1] / (precisions[:-1] + recalls[:-1] + 1e-12)
        return float(thresholds[int(np.argmax(f1_scores))])

    if criterion == "cost":
        grid = np.linspace(0.01, 0.99, 199)
        y_true = np.asarray(y_train, dtype=int)
        best_thr = 0.5
        best_cost = float("inf")
        for thr in grid:
            preds = (oof_probs >= thr).astype(int)
            fp = int(np.sum((preds == 1) & (y_true == 0)))
            fn = int(np.sum((preds == 0) & (y_true == 1)))
            cost = fn * cost_fn + fp * cost_fp
            if cost < best_cost:
                best_cost = cost
                best_thr = float(thr)
        return best_thr

    raise ValueError(f"Criterio no soportado: '{criterion}'. Usa 'f1' o 'cost'.")


def build_balanced_class_weight_rf(cyclical_time: bool = True) -> SklearnPipeline:
    """Alternativa al undersampling: entrena Random Forest con el 100% de los datos y pesos balanceados."""
    return SklearnPipeline(
        [
            ("features", FraudFeatureTransformer(cyclical_time=cyclical_time)),
            ("scaler", StandardScaler()),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=12,
                    max_features="sqrt",
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def build_undersampled_model_grids(cyclical_time: bool = True) -> dict[str, tuple[object, dict[str, list[object]]]]:
    """Construye los 3 pipelines con undersampling interno por fold (RF, Gradient Boosting y Stacking)."""
    from imblearn.pipeline import Pipeline as ImbPipeline
    from imblearn.under_sampling import RandomUnderSampler

    pipe_rf = ImbPipeline(
        [
            ("features", FraudFeatureTransformer(cyclical_time=cyclical_time)),
            ("under", RandomUnderSampler(random_state=RANDOM_STATE)),
            ("scaler", StandardScaler()),
            ("rf", RandomForestClassifier(random_state=RANDOM_STATE)),
        ]
    )
    grid_rf = {
        "under__sampling_strategy": [0.05, 0.1, 0.5],
        "rf__n_estimators": [100, 200],
        "rf__max_depth": [None, 10],
        "rf__max_features": ["sqrt"],
    }

    pipe_gb = ImbPipeline(
        [
            ("features", FraudFeatureTransformer(cyclical_time=cyclical_time)),
            ("under", RandomUnderSampler(random_state=RANDOM_STATE)),
            ("scaler", StandardScaler()),
            ("gb", GradientBoostingClassifier(random_state=RANDOM_STATE)),
        ]
    )
    grid_gb = {
        "under__sampling_strategy": [0.05, 0.1, 0.5],
        "gb__n_estimators": [100, 200],
        "gb__learning_rate": [0.05, 0.1],
        "gb__max_depth": [3],
    }

    base_learners = [
        ("lr", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ("knn", KNeighborsClassifier(n_neighbors=5)),
        ("rf", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)),
    ]
    pipe_stack = ImbPipeline(
        [
            ("features", FraudFeatureTransformer(cyclical_time=cyclical_time)),
            ("under", RandomUnderSampler(random_state=RANDOM_STATE)),
            ("scaler", StandardScaler()),
            (
                "stacking",
                StackingClassifier(
                    estimators=base_learners,
                    final_estimator=LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                    cv=5,
                ),
            ),
        ]
    )
    grid_stack = {
        "under__sampling_strategy": [0.05, 0.1, 0.5],
        "stacking__final_estimator__C": [0.1, 1.0, 10.0],
    }

    return {
        "Random Forest": (pipe_rf, grid_rf),
        "Gradient Boosting": (pipe_gb, grid_gb),
        "Stacking (LR + KNN + RF)": (pipe_stack, grid_stack),
    }


def run_case2_pipeline() -> pd.DataFrame:
    """Ejecuta el entrenamiento, búsqueda de hiperparámetros y comparación en Test del Caso 2."""
    df = pd.read_csv(resolve_dataset_path("creditcard.csv", "02_fraud"))
    X, y = prepare_fraud_dataframe(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    results: list[dict[str, object]] = []
    fitted_models: dict[str, BaseEstimator] = {}
    cv_scores: dict[str, float] = {}

    for name, (pipe, param_grid) in build_undersampled_model_grids().items():
        search = GridSearchCV(
            pipe,
            param_grid=param_grid,
            cv=cv,
            scoring="average_precision",
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        fitted_models[name] = search.best_estimator_
        cv_scores[name] = float(search.best_score_)
        res = evaluate_classifier(search.best_estimator_, X_test, y_test, name, threshold=0.5)
        res["AUPRC_CV"] = cv_scores[name]
        results.append(res)

    best_name = max(cv_scores, key=cv_scores.get)
    best_model = fitted_models[best_name]
    opt_thr = optimize_threshold_cv(best_model, X_train, y_train, cv=cv, criterion="f1")
    opt_res = evaluate_classifier(
        best_model, X_test, y_test, f"{best_name} (umbral óptimo CV)", threshold=opt_thr
    )
    opt_res["AUPRC_CV"] = cv_scores[best_name]
    results.append(opt_res)

    # Modelo adicional con pesos de clase sobre el 100% de los datos
    cw_rf = build_balanced_class_weight_rf()
    cw_rf.fit(X_train, y_train)
    cw_res = evaluate_classifier(cw_rf, X_test, y_test, "Random Forest (class_weight, 100% train)")
    cw_res["AUPRC_CV"] = np.nan
    results.append(cw_res)

    return pd.DataFrame(results).set_index("Modelo")


if __name__ == "__main__":
    summary_df = run_case2_pipeline()
    print(summary_df.round(4).to_string())
