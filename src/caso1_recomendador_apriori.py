"""Caso 1: Sistema de Recomendación de Películas mediante Reglas de Asociación (Apriori).

Mejoras respecto a la versión inicial:
1. Limpieza desacoplada y verificada del catálogo MovieLens + TMDB (`build_movie_catalog`).
2. Manejo seguro de películas fuera del vocabulario (sin `KeyError`).
3. Recomendador tanto por película individual (`recommend_from_movie`) como por historial
   completo del usuario (`recommend_from_basket`), aprovechando reglas compuestas (2->1, 3->1)
   y excluyendo películas ya vistas.
4. Evaluación cuantitativa del compromiso cobertura vs. fiabilidad (`evaluate_rule_coverage`).
"""

from __future__ import annotations

from collections.abc import Iterable
import numpy as np
import pandas as pd

from src.utils import resolve_dataset_path


def build_movie_catalog(links: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    """Construye un catálogo único `movieId -> etiqueta` ('Título (año)') limpiando TMDB.

    Elimina filas corruptas donde `id` no es numérico, deduplica `id` de TMDB,
    descarta registros sin título y desambigua remakes con el mismo título y año.
    """
    meta = metadata[["id", "title", "release_date"]].copy()
    meta["id"] = pd.to_numeric(meta["id"], errors="coerce")
    meta = meta.dropna(subset=["id", "title"]).copy()
    meta["id"] = meta["id"].astype(int)
    meta = meta.drop_duplicates(subset="id", keep="first")

    years = pd.to_datetime(meta["release_date"], errors="coerce").dt.year.astype("Int64")
    year_str = years.astype(str).replace("<NA>", "s/a")
    meta["year_str"] = year_str

    lnk = links[["movieId", "tmdbId"]].dropna(subset=["tmdbId"]).copy()
    lnk["tmdbId"] = lnk["tmdbId"].astype(int)

    catalog = lnk.merge(meta, left_on="tmdbId", right_on="id", how="inner")
    catalog["etiqueta"] = catalog["title"] + " (" + catalog["year_str"] + ")"

    duplicated_labels = catalog["etiqueta"].duplicated(keep=False)
    if duplicated_labels.any():
        catalog.loc[duplicated_labels, "etiqueta"] = (
            catalog.loc[duplicated_labels, "etiqueta"]
            + " [id "
            + catalog.loc[duplicated_labels, "movieId"].astype(str)
            + "]"
        )

    catalog = catalog[["movieId", "etiqueta"]].drop_duplicates(subset="movieId").reset_index(drop=True)
    return catalog


def filter_positive_ratings(
    ratings: pd.DataFrame,
    catalog: pd.DataFrame,
    min_rating: float = 4.0,
) -> pd.DataFrame:
    """Filtra preferencias positivas (`rating >= min_rating`) y asigna etiquetas legibles."""
    positive = ratings.loc[ratings["rating"] >= min_rating].copy()
    positive = positive.merge(catalog, on="movieId", how="left")
    positive["etiqueta"] = positive["etiqueta"].fillna(
        "Película sin título [id " + positive["movieId"].astype(str) + "]"
    )
    return positive


def build_user_transactions(positive_ratings: pd.DataFrame) -> list[list[str]]:
    """Agrupa las películas bien calificadas por cada usuario en listas de transacciones únicas."""
    return (
        positive_ratings.groupby("userId")["etiqueta"]
        .apply(lambda s: sorted(set(s)))
        .tolist()
    )


def encode_transactions(transactions: list[list[str]]) -> pd.DataFrame:
    """Transforma la lista de transacciones en una matriz booleana One-Hot (usuarios x películas)."""
    from mlxtend.preprocessing import TransactionEncoder

    encoder = TransactionEncoder()
    matrix = encoder.fit(transactions).transform(transactions)
    return pd.DataFrame(matrix, columns=encoder.columns_)


def mine_association_rules(
    df_encoded: pd.DataFrame,
    min_support: float = 0.10,
    min_confidence: float = 0.50,
    max_len: int | None = None,
    metric: str = "confidence",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ejecuta Apriori y extrae reglas de asociación con los umbrales indicados."""
    from mlxtend.frequent_patterns import apriori, association_rules

    itemsets = apriori(
        df_encoded,
        min_support=min_support,
        max_len=max_len,
        use_colnames=True,
    )
    if itemsets.empty:
        return itemsets, pd.DataFrame()

    threshold = min_confidence if metric == "confidence" else 0.0
    rules = association_rules(itemsets, metric=metric, min_threshold=threshold)
    return itemsets, rules


def format_rules(rules: pd.DataFrame) -> pd.DataFrame:
    """Convierte columnas `frozenset` (`antecedents`, `consequents`) en cadenas legibles."""
    formatted = rules.copy()
    if "antecedents" in formatted.columns:
        formatted["antecedents"] = formatted["antecedents"].apply(lambda s: " + ".join(sorted(s)))
    if "consequents" in formatted.columns:
        formatted["consequents"] = formatted["consequents"].apply(lambda s: " + ".join(sorted(s)))
    return formatted


def recommend_from_movie(
    movie_label: str,
    rules: pd.DataFrame,
    top_n: int = 5,
    min_lift: float = 1.0,
) -> pd.DataFrame:
    """Recomienda películas a partir de un único título antecedente (reglas 1 -> Y)."""
    return recommend_from_basket([movie_label], rules=rules, top_n=top_n, min_lift=min_lift, exact_single=True)


def recommend_from_basket(
    liked_movies: Iterable[str],
    rules: pd.DataFrame,
    top_n: int = 5,
    min_lift: float = 1.0,
    exact_single: bool = False,
) -> pd.DataFrame:
    """Recomienda películas dado un conjunto de películas que le gustaron al usuario.

    Aprovecha tanto reglas simples (1->1) como compuestas (2->1, 3->1) cuyos antecedentes
    estén contenidos en el historial del usuario, excluyendo películas ya vistas.
    """
    cols = ["recommendation", "matched_rule", "confidence", "lift", "support"]
    liked_set = frozenset(liked_movies)
    if not liked_set or rules.empty:
        return pd.DataFrame(columns=cols)

    valid = rules[rules["lift"] > min_lift].copy()
    if exact_single and len(liked_set) == 1:
        valid = valid[valid["antecedents"] == liked_set]
    else:
        valid = valid[valid["antecedents"].apply(lambda ant: ant.issubset(liked_set))]

    if valid.empty:
        return pd.DataFrame(columns=cols)

    rows: list[dict[str, object]] = []
    for _, row in valid.iterrows():
        unseen_targets = sorted(row["consequents"] - liked_set)
        ant_text = " + ".join(sorted(row["antecedents"]))
        for target in unseen_targets:
            rows.append(
                {
                    "recommendation": target,
                    "matched_rule": ant_text,
                    "confidence": float(row["confidence"]),
                    "lift": float(row["lift"]),
                    "support": float(row["support"]),
                }
            )

    if not rows:
        return pd.DataFrame(columns=cols)

    rec_df = pd.DataFrame(rows)
    rec_df = (
        rec_df.sort_values(["lift", "confidence", "support"], ascending=False)
        .drop_duplicates(subset="recommendation", keep="first")
        .head(top_n)
        .reset_index(drop=True)
    )
    return rec_df


def evaluate_rule_coverage(rules: pd.DataFrame, total_catalog_items: int) -> dict[str, float | int]:
    """Cuantifica cobertura sobre el catálogo y mediana de confianza/lift de un conjunto de reglas."""
    positive_rules = rules[rules["lift"] > 1.0] if not rules.empty else rules
    if positive_rules.empty or total_catalog_items <= 0:
        return {
            "n_rules": 0,
            "active_antecedent_items": 0,
            "catalog_coverage_pct": 0.0,
            "median_confidence": np.nan,
            "median_lift": np.nan,
        }

    covered_items = set().union(*positive_rules["antecedents"])
    return {
        "n_rules": int(len(positive_rules)),
        "active_antecedent_items": int(len(covered_items)),
        "catalog_coverage_pct": round(len(covered_items) / total_catalog_items * 100, 2),
        "median_confidence": round(float(positive_rules["confidence"].median()), 3),
        "median_lift": round(float(positive_rules["lift"].median()), 3),
    }


def run_case1_pipeline(min_support: float = 0.10, min_confidence: float = 0.50) -> dict[str, object]:
    """Ejecuta de extremo a extremo el Caso 1 desde `data/01_movies/`."""
    ratings = pd.read_csv(resolve_dataset_path("ratings_small.csv", "01_movies"))
    links = pd.read_csv(resolve_dataset_path("links_small.csv", "01_movies"))
    metadata = pd.read_csv(resolve_dataset_path("movies_metadata.csv", "01_movies"), low_memory=False)

    catalog = build_movie_catalog(links, metadata)
    positive = filter_positive_ratings(ratings, catalog, min_rating=4.0)
    transactions = build_user_transactions(positive)
    df_encoded = encode_transactions(transactions)
    itemsets, rules = mine_association_rules(
        df_encoded, min_support=min_support, min_confidence=min_confidence
    )
    coverage = evaluate_rule_coverage(rules, total_catalog_items=df_encoded.shape[1])

    return {
        "catalog_size": len(catalog),
        "n_transactions": len(transactions),
        "n_items": df_encoded.shape[1],
        "itemsets": itemsets,
        "rules": rules,
        "coverage": coverage,
    }


if __name__ == "__main__":
    summary = run_case1_pipeline()
    print("Caso 1 ejecutado correctamente:")
    print(f"  Transacciones: {summary['n_transactions']} | Películas: {summary['n_items']}")
    print(f"  Cobertura y métricas: {summary['coverage']}")
