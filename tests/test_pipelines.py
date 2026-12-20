"""Pruebas automatizadas para los transformadores y recomendadores de los 3 casos."""

from __future__ import annotations

import unittest
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.caso1_recomendador_apriori import (
    build_movie_catalog,
    evaluate_rule_coverage,
    recommend_from_basket,
    recommend_from_movie,
)
from src.caso2_fraude_ensambles import (
    FraudFeatureTransformer,
    evaluate_classifier,
    optimize_threshold_cv,
)
from src.caso3_precios_regularizacion import (
    HousingFeatureEngineer,
    SkewnessLogTransformer,
    build_housing_preprocessor,
)


class TestCaso1Recomendador(unittest.TestCase):
    def test_build_movie_catalog_cleans_corrupt_and_disambiguates_remakes(self) -> None:
        links = pd.DataFrame(
            {
                "movieId": [1, 2, 3, 4],
                "tmdbId": [100.0, 200.0, 300.0, np.nan],
            }
        )
        metadata = pd.DataFrame(
            {
                "id": ["100", "1997-08-20", "100", "200", "300"],
                "title": ["Hamlet", np.nan, "Hamlet", "Hamlet", "The Matrix"],
                "release_date": ["2000-05-12", "bad", "2000-05-12", "2000-12-10", "1999-03-30"],
            }
        )
        catalog = build_movie_catalog(links, metadata)
        self.assertEqual(len(catalog), 3)
        self.assertTrue(catalog["movieId"].is_unique)
        self.assertTrue(catalog["etiqueta"].is_unique)
        self.assertIn("The Matrix (1999)", set(catalog["etiqueta"]))

    def test_recommend_from_basket_uses_multi_item_rules_and_excludes_watched(self) -> None:
        rules = pd.DataFrame(
            {
                "antecedents": [
                    frozenset(["Star Wars (1977)"]),
                    frozenset(["Star Wars (1977)", "The Matrix (1999)"]),
                    frozenset(["Fargo (1996)"]),
                ],
                "consequents": [
                    frozenset(["The Empire Strikes Back (1980)"]),
                    frozenset(["Fight Club (1999)", "The Matrix (1999)"]),
                    frozenset(["LOTR (2001)"]),
                ],
                "support": [0.23, 0.12, 0.05],
                "confidence": [0.80, 0.88, 0.21],
                "lift": [2.90, 4.10, 0.89],
            }
        )
        # Single movie query
        single = recommend_from_movie("Star Wars (1977)", rules)
        self.assertEqual(list(single["recommendation"]), ["The Empire Strikes Back (1980)"])

        # Unknown movie returns empty DataFrame safely (no KeyError)
        unknown = recommend_from_movie("Película Inexistente (2099)", rules)
        self.assertTrue(unknown.empty)

        # Basket query triggers 2->1 rule and excludes already watched 'The Matrix (1999)'
        basket = recommend_from_basket(["Star Wars (1977)", "The Matrix (1999)"], rules)
        self.assertEqual(basket.iloc[0]["recommendation"], "Fight Club (1999)")
        self.assertNotIn("The Matrix (1999)", set(basket["recommendation"]))

        cov = evaluate_rule_coverage(rules, total_catalog_items=100)
        self.assertEqual(cov["n_rules"], 2)
        self.assertEqual(cov["active_antecedent_items"], 2)


class TestCaso2Fraude(unittest.TestCase):
    def test_cyclical_time_continuity_around_midnight(self) -> None:
        df = pd.DataFrame(
            {
                "Time": [23 * 3600 + 59 * 60, 60.0],  # 23:59 y 00:01
                "Amount": [0.0, 150.0],
                "V1": [0.1, -0.2],
            }
        )
        tx = FraudFeatureTransformer(cyclical_time=True)
        out = tx.fit_transform(df)
        self.assertIn("Log_Amount", out.columns)
        self.assertIn("Hora_sin", out.columns)
        self.assertIn("Hora_cos", out.columns)
        self.assertNotIn("Time", out.columns)

        # Distancia euclidiana entre 23:59 y 00:01 debe ser casi cero en codificación cíclica
        p1 = out.loc[0, ["Hora_sin", "Hora_cos"]].to_numpy()
        p2 = out.loc[1, ["Hora_sin", "Hora_cos"]].to_numpy()
        self.assertLess(float(np.linalg.norm(p1 - p2)), 0.02)

    def test_threshold_optimization_f1_and_cost(self) -> None:
        rng = np.random.default_rng(42)
        X = pd.DataFrame(
            {
                "Time": rng.uniform(0, 86400, 120),
                "Amount": rng.exponential(50, 120),
                "V1": np.concatenate([rng.normal(0, 1, 100), rng.normal(3.0, 1, 20)]),
            }
        )
        y = pd.Series([0] * 100 + [1] * 20)
        pipe = Pipeline(
            [
                ("feat", FraudFeatureTransformer(cyclical_time=True)),
                ("lr", LogisticRegression(random_state=42)),
            ]
        )
        pipe.fit(X, y)
        cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
        thr_f1 = optimize_threshold_cv(pipe, X, y, cv=cv, criterion="f1", n_jobs=1)
        thr_cost = optimize_threshold_cv(pipe, X, y, cv=cv, criterion="cost", n_jobs=1)
        self.assertTrue(0.0 < thr_f1 < 1.0)
        self.assertTrue(0.0 < thr_cost < 1.0)

        metrics = evaluate_classifier(pipe, X, y, "LR Test", threshold=thr_f1)
        self.assertGreaterEqual(metrics["AUPRC"], 0.7)


class TestCaso3Viviendas(unittest.TestCase):
    def test_feature_engineer_and_no_leakage_skew_pipeline(self) -> None:
        df = pd.DataFrame(
            {
                "Id": list(range(1, 21)),
                "YearBuilt": [1995] * 10 + [2005] * 10,
                "YearRemodAdd": [1996] * 19 + [2010],  # Última fila tendrá YrSold < YearRemodAdd
                "YrSold": [2008] * 20,
                "GarageYrBlt": [np.nan] * 5 + [1995.0] * 5 + [2005.0] * 10,
                "GarageArea": [0] * 5 + [450] * 15,
                "TotalBsmtSF": [800] * 20,
                "1stFlrSF": [900] * 20,
                "2ndFlrSF": [0] * 10 + [500] * 10,
                "FullBath": [2] * 20,
                "HalfBath": [1] * 20,
                "BsmtFullBath": [0] * 20,
                "BsmtHalfBath": [0] * 20,
                "OverallQual": [5 + (i % 4) for i in range(20)],
                "OverallCond": [5] * 20,
                "PoolQC": [np.nan] * 20,
                "ExterQual": ["TA"] * 10 + ["Gd"] * 10,
                "Neighborhood": ["NAmes"] * 12 + ["CollgCr"] * 8,
                "SkewedLot": [100.0] * 18 + [5000.0, 12000.0],
            }
        )
        y = np.log1p(np.linspace(120_000, 280_000, 20))

        eng = HousingFeatureEngineer(impute_garage_year_with_built=True).fit_transform(df)
        # GarageYrBlt faltante se imputa con YearBuilt (1995), no con 0
        self.assertEqual(float(eng.loc[0, "GarageYrBlt"]), 1995.0)
        # AniosRemodel nunca es negativo aunque YrSold < YearRemodAdd
        self.assertEqual(int(eng.loc[19, "AniosRemodel"]), 0)
        self.assertEqual(int(eng.loc[0, "HasGarage"]), 0)
        self.assertEqual(int(eng.loc[10, "HasGarage"]), 1)

        model = Pipeline(
            [
                ("prep", build_housing_preprocessor(skew_threshold=0.75)),
                ("lasso", Lasso(alpha=0.01, random_state=42)),
            ]
        )
        model.fit(df, y)
        preds = model.predict(df)
        self.assertEqual(preds.shape, (20,))
        self.assertFalse(np.isnan(preds).any())


if __name__ == "__main__":
    unittest.main()
