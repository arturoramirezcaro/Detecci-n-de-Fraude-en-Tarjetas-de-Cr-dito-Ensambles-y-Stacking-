"""Caso 3: Estimación del Precio de Viviendas con Regularización (Ridge, Lasso y Elastic Net).

Mejoras respecto a la versión inicial:
1. Eliminación total de data leakage en la corrección de asimetría:
   `SkewnessLogTransformer` detecta qué variables numéricas superan `skew_threshold` usando
   exclusivamente el fold de entrenamiento activo dentro de `Pipeline` / `GridSearchCV`.
2. Protección numérica ante diferencias negativas (`YrSold < YearRemodAdd` o `YearBuilt`)
   mediante `np.maximum(0, ...)` y `np.clip(..., 0, None)` antes de aplicar `log1p`.
3. Imputación coherente de `GarageYrBlt`: cuando una vivienda no tiene garaje, imputar `0`
   introduce un salto artificial de ~2,000 años en modelos lineales; ahora se imputa con
   `YearBuilt` mientras la variable binaria `HasGarage` captura la ausencia del garaje.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.utils import RANDOM_STATE, resolve_dataset_path

NONE_IF_NA_COLS = [
    "PoolQC",
    "MiscFeature",
    "Alley",
    "Fence",
    "FireplaceQu",
    "MasVnrType",
    "GarageType",
    "GarageFinish",
    "GarageQual",
    "GarageCond",
    "BsmtQual",
    "BsmtCond",
    "BsmtExposure",
    "BsmtFinType1",
    "BsmtFinType2",
]

QUALITY_SCALE = {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}
QUALITY_ORDINAL_COLS = [
    "ExterQual",
    "ExterCond",
    "BsmtQual",
    "BsmtCond",
    "HeatingQC",
    "KitchenQual",
    "FireplaceQu",
    "GarageQual",
    "GarageCond",
    "PoolQC",
]
BSMT_EXPOSURE_SCALE = {"None": 0, "No": 1, "Mn": 2, "Av": 3, "Gd": 4}
BSMT_FIN_SCALE = {"None": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6}
GARAGE_FINISH_SCALE = {"None": 0, "Unf": 1, "RFn": 2, "Fin": 3}


class HousingFeatureEngineer(BaseEstimator, TransformerMixin):
    """Limpieza semántica e ingeniería de variables para Ames Housing compatible con Pipeline."""

    def __init__(self, impute_garage_year_with_built: bool = True) -> None:
        self.impute_garage_year_with_built = impute_garage_year_with_built

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> HousingFeatureEngineer:
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        if "Id" in df.columns:
            df = df.drop(columns=["Id"])

        present_none_cols = [c for c in NONE_IF_NA_COLS if c in df.columns]
        if present_none_cols:
            df[present_none_cols] = df[present_none_cols].astype("object").fillna("None")

        if "MasVnrArea" in df.columns:
            df["MasVnrArea"] = df["MasVnrArea"].fillna(0.0)

        if "GarageYrBlt" in df.columns:
            if self.impute_garage_year_with_built and "YearBuilt" in df.columns:
                df["GarageYrBlt"] = df["GarageYrBlt"].fillna(df["YearBuilt"])
            else:
                df["GarageYrBlt"] = df["GarageYrBlt"].fillna(0.0)

        if "MSSubClass" in df.columns:
            df["MSSubClass"] = df["MSSubClass"].astype(str)

        for col in QUALITY_ORDINAL_COLS:
            if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].map(QUALITY_SCALE).fillna(0)

        if "BsmtExposure" in df.columns and not pd.api.types.is_numeric_dtype(df["BsmtExposure"]):
            df["BsmtExposure"] = df["BsmtExposure"].map(BSMT_EXPOSURE_SCALE).fillna(0)

        for col in ("BsmtFinType1", "BsmtFinType2"):
            if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].map(BSMT_FIN_SCALE).fillna(0)

        if "GarageFinish" in df.columns and not pd.api.types.is_numeric_dtype(df["GarageFinish"]):
            df["GarageFinish"] = df["GarageFinish"].map(GARAGE_FINISH_SCALE).fillna(0)

        # Ingeniería de variables con cotas no negativas en antigüedades
        if {"TotalBsmtSF", "1stFlrSF", "2ndFlrSF"}.issubset(df.columns):
            df["TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]

        if {"FullBath", "HalfBath", "BsmtFullBath", "BsmtHalfBath"}.issubset(df.columns):
            df["TotalBath"] = (
                df["FullBath"]
                + 0.5 * df["HalfBath"]
                + df["BsmtFullBath"]
                + 0.5 * df["BsmtHalfBath"]
            )

        if {"YrSold", "YearBuilt"}.issubset(df.columns):
            df["Antiguedad"] = np.maximum(0, df["YrSold"] - df["YearBuilt"])

        if {"YrSold", "YearRemodAdd"}.issubset(df.columns):
            df["AniosRemodel"] = np.maximum(0, df["YrSold"] - df["YearRemodAdd"])

        if {"YearRemodAdd", "YearBuilt"}.issubset(df.columns):
            df["IsRemodeled"] = (df["YearRemodAdd"] != df["YearBuilt"]).astype(int)

        porch_cols = ["OpenPorchSF", "3SsnPorch", "EnclosedPorch", "ScreenPorch", "WoodDeckSF"]
        if set(porch_cols).issubset(df.columns):
            df["TotalPorchSF"] = df[porch_cols].sum(axis=1)

        if {"OverallQual", "OverallCond"}.issubset(df.columns):
            df["OverallGrade"] = df["OverallQual"] * df["OverallCond"]

        if "PoolArea" in df.columns:
            df["HasPool"] = (df["PoolArea"] > 0).astype(int)
        if "2ndFlrSF" in df.columns:
            df["Has2ndFloor"] = (df["2ndFlrSF"] > 0).astype(int)
        if "GarageArea" in df.columns:
            df["HasGarage"] = (df["GarageArea"] > 0).astype(int)
        if "TotalBsmtSF" in df.columns:
            df["HasBsmt"] = (df["TotalBsmtSF"] > 0).astype(int)
        if "Fireplaces" in df.columns:
            df["HasFireplace"] = (df["Fireplaces"] > 0).astype(int)

        return df


class SkewnessLogTransformer(BaseEstimator, TransformerMixin):
    """Aplica `log1p` solo a columnas numéricas no binarias cuya asimetría en Train supera el umbral.

    Al vivir dentro del `Pipeline`, evita el data leakage entre folds de validación cruzada.
    """

    def __init__(self, skew_threshold: float = 0.75) -> None:
        self.skew_threshold = skew_threshold

    def fit(self, X: np.ndarray | pd.DataFrame, y: pd.Series | None = None) -> SkewnessLogTransformer:
        arr = np.asarray(X, dtype=float)
        n_features = arr.shape[1]
        skewed_indices: list[int] = []

        for j in range(n_features):
            col = arr[:, j]
            valid = col[~np.isnan(col)]
            if len(valid) < 3 or np.unique(valid).size <= 2 or np.min(valid) < 0:
                continue
            skew_val = abs(float(pd.Series(valid).skew()))
            if skew_val > self.skew_threshold:
                skewed_indices.append(j)

        self.skewed_indices_ = skewed_indices
        self.n_features_in_ = n_features
        return self

    def transform(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        arr = np.array(X, dtype=float, copy=True)
        if self.skewed_indices_:
            clipped = np.clip(arr[:, self.skewed_indices_], 0.0, None)
            arr[:, self.skewed_indices_] = np.log1p(clipped)
        return arr

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)
        return np.asarray(input_features, dtype=object)


def remove_ames_recommended_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Elimina los outliers extremos documentados por De Cock (GrLivArea > 4000 y SalePrice < 300k)."""
    if {"GrLivArea", "SalePrice"}.issubset(df.columns):
        mask = (df["GrLivArea"] > 4000) & (df["SalePrice"] < 300_000)
        return df.loc[~mask].reset_index(drop=True)
    return df.copy()


def build_housing_preprocessor(
    skew_threshold: float = 0.75,
    impute_garage_year_with_built: bool = True,
) -> Pipeline:
    """Crea el pipeline completo de preprocesamiento sin fuga de datos entre folds."""
    numeric_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("log_skew", SkewnessLogTransformer(skew_threshold=skew_threshold)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    column_tx = ColumnTransformer(
        [
            ("num", numeric_pipe, make_column_selector(dtype_include=np.number)),
            ("cat", categorical_pipe, make_column_selector(dtype_exclude=np.number)),
        ]
    )
    return Pipeline(
        [
            (
                "engineer",
                HousingFeatureEngineer(impute_garage_year_with_built=impute_garage_year_with_built),
            ),
            ("columns", column_tx),
        ]
    )


def evaluate_regression_model(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test_log: pd.Series | np.ndarray,
    model_name: str,
) -> dict[str, object]:
    """Evalúa un modelo de regresión tanto en escala logarítmica como en dólares reales."""
    y_pred_log = model.predict(X_test)
    real_dollars = np.expm1(y_test_log)
    pred_dollars = np.expm1(y_pred_log)
    reg_step = model.steps[-1][1]
    coefs = np.ravel(reg_step.coef_)

    return {
        "Modelo": model_name,
        "RMSE (log)": float(np.sqrt(mean_squared_error(y_test_log, y_pred_log))),
        "R2": float(r2_score(y_test_log, y_pred_log)),
        "RMSE ($)": float(np.sqrt(mean_squared_error(real_dollars, pred_dollars))),
        "MAE ($)": float(mean_absolute_error(real_dollars, pred_dollars)),
        "Coef. != 0": int(np.sum(np.abs(coefs) > 1e-12)),
        "Total Coef.": int(len(coefs)),
    }


def run_case3_pipeline() -> pd.DataFrame:
    """Ejecuta de extremo a extremo el Caso 3 (OLS, Ridge, Lasso y Elastic Net) sobre Ames Housing."""
    raw_df = pd.read_csv(resolve_dataset_path("train.csv", "03_housing"))
    df = remove_ames_recommended_outliers(raw_df)

    X = df.drop(columns=["SalePrice"])
    y_log = np.log1p(df["SalePrice"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_log, test_size=0.2, random_state=RANDOM_STATE
    )
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    results: list[dict[str, object]] = []

    # 0. Referencia sin regularización
    pipe_ols = Pipeline([("prep", build_housing_preprocessor()), ("ols", LinearRegression())])
    pipe_ols.fit(X_train, y_train)
    ols_res = evaluate_regression_model(pipe_ols, X_test, y_test, "Regresión Lineal (OLS)")
    ols_res["RMSE CV (log)"] = np.nan
    results.append(ols_res)

    # 1. Modelos regularizados: Ridge, Lasso y Elastic Net
    search_specs = [
        (
            "Ridge (L2)",
            Pipeline([("prep", build_housing_preprocessor()), ("reg", Ridge(random_state=RANDOM_STATE))]),
            {"reg__alpha": np.logspace(-2, 3, 60)},
        ),
        (
            "Lasso (L1)",
            Pipeline(
                [
                    ("prep", build_housing_preprocessor()),
                    ("reg", Lasso(random_state=RANDOM_STATE, max_iter=50_000)),
                ]
            ),
            {"reg__alpha": np.logspace(-5, -1, 60)},
        ),
        (
            "Elastic Net",
            Pipeline(
                [
                    ("prep", build_housing_preprocessor()),
                    ("reg", ElasticNet(random_state=RANDOM_STATE, max_iter=50_000)),
                ]
            ),
            {
                "reg__alpha": np.logspace(-5, -1, 30),
                "reg__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9],
            },
        ),
    ]

    for name, pipe, grid in search_specs:
        search = GridSearchCV(
            pipe,
            param_grid=grid,
            cv=cv,
            scoring="neg_mean_squared_error",
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        res = evaluate_regression_model(search.best_estimator_, X_test, y_test, name)
        res["RMSE CV (log)"] = float(np.sqrt(-search.best_score_))
        results.append(res)

    cols = ["RMSE CV (log)", "RMSE (log)", "R2", "RMSE ($)", "MAE ($)", "Coef. != 0", "Total Coef."]
    return pd.DataFrame(results).set_index("Modelo")[cols]


if __name__ == "__main__":
    summary_df = run_case3_pipeline()
    print(summary_df.round(4).to_string())
