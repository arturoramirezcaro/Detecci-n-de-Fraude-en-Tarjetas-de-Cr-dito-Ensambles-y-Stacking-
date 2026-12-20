# Guía de Datasets (`data/`)

Los archivos `.csv` originales no se versionan en Git por su tamaño (están excluidos en `.gitignore`). Descárgalos desde Kaggle y colócalos en las subcarpetas correspondientes.

> **Nota:** Tanto los scripts de `src/` como los notebooks de `notebooks/` detectan automáticamente los archivos si están en estas carpetas, en la raíz del proyecto o si se suben dinámicamente en Google Colab.

---

## 1. Caso 1 — Recomendación de Películas (`data/01_movies/`)
- **Fuente oficial (Kaggle):** [The Movies Dataset](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset)
- **Archivos requeridos:**
  - `ratings_small.csv` (100,004 calificaciones de 671 usuarios)
  - `links_small.csv` (tabla puente `movieId` MovieLens ↔ `tmdbId`)
  - `movies_metadata.csv` (metadatos TMDB: título y año de estreno)

```bash
kaggle datasets download -d rounakbanik/the-movies-dataset -p data/01_movies --unzip
```

---

## 2. Caso 2 — Detección de Fraude con Tarjeta de Crédito (`data/02_fraud/`)
- **Fuente oficial (Kaggle):** [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Archivo requerido:**
  - `creditcard.csv` (284,807 transacciones europeas; 0.172% de fraude)

```bash
kaggle datasets download -d mlg-ulb/creditcardfraud -p data/02_fraud --unzip
```

---

## 3. Caso 3 — Precio de Viviendas (`data/03_housing/`)
- **Fuente oficial (Kaggle):** [House Prices - Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)
- **Archivo requerido:**
  - `train.csv` (1,460 viviendas con 79 variables predictoras y `SalePrice`)

```bash
kaggle competitions download -c house-prices-advanced-regression-techniques -p data/03_housing
```
