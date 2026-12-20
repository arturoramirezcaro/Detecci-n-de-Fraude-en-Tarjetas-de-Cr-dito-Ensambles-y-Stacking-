# Portafolio de Machine Learning Aplicado: 3 Casos de Negocio

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikitlearn&logoColor=white)
![imbalanced-learn](https://img.shields.io/badge/imbalanced--learn-0.12%2B-257de0)
![mlxtend](https://img.shields.io/badge/mlxtend-Apriori-0e3d7e)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

Repositorio que resuelve de extremo a extremo **tres problemas reales de negocio** aplicando minería de patrones, aprendizaje supervisado sobre clases extremadamente desbalanceadas y regresión regularizada en alta dimensión, siguiendo buenas prácticas de ingeniería de *Machine Learning* (**pipelines sin *data leakage***, validación cruzada, calibración de umbrales y código modular con pruebas unitarias).

---

## Resumen Ejecutivo de Resultados (Conjunto de Test)

| Caso de Negocio | Dataset (Kaggle) | Enfoque / Algoritmo Ganador | Resultado Principal en Test |
|---|---|---|---|
| **1. Recomendación en Streaming** | *The Movies Dataset* (100,004 ratings · 671 usuarios) | **Reglas de Asociación (Apriori)** (`rating ≥ 4`, `support ≥ 0.10`, `conf ≥ 0.50`) | **826 reglas** con Lift entre **1.22 y 6.40**; diagnóstico de asociaciones negativas (`Lift < 1`) y cuantificación del límite de cobertura (**0.84%–3.50%**) |
| **2. Detección de Fraude Bancario** | *Credit Card Fraud* (283,726 transacciones · **0.17% fraude**) | **Random Forest & Stacking** (`LR + KNN + RF`) con submuestreo interno + ajuste de umbral CV | **Recall 77.9% – 78.9%**, **F1 = 0.77**, **PR-AUC = 0.68**; ajuste de umbral *out-of-fold* reduce falsas alarmas a **14 en 56,651** pagos legítimos (**Precision 82.7%**) |
| **3. Tasación Inmobiliaria** | *Ames House Prices* (1,458 viviendas · 79 → **265 variables**) | **Regresión Lasso ($L_1$)** ($\alpha = 0.00058$) frente a OLS, Ridge y Elastic Net | **$R^2 = 0.9269$**, **RMSE (log) = 0.1110**, **MAE = \$13,750**; selección automática de **98 de 265 variables** (elimina 167 redundantes) |

---

## Detalle de los 3 Casos

### Caso 1 · Sistema de Recomendación de Películas con Reglas de Asociación
- **Notebook:** [`notebooks/01_recomendacion_peliculas_apriori.ipynb`](notebooks/01_recomendacion_peliculas_apriori.ipynb) | **Módulo:** [`src/caso1_recomendador_apriori.py`](src/caso1_recomendador_apriori.py)
- **Ingeniería de datos:** cruce y saneamiento entre MovieLens (`ratings_small`, `links_small`) y TMDB (`movies_metadata`), corrigiendo filas corruptas, IDs duplicados y desambiguando *remakes* mediante etiquetas `Título (año)`.
- **Hallazgos clave:**
  - Las reglas de mayor afinidad conectan sagas cinematográficas (*El Señor de los Anillos*, *Star Wars*, *El Padrino*) con confianzas de **0.85–1.00** y **Lift hasta 6.40**.
  - Con `min_support = 0.05` emergen asociaciones negativas débiles (**Lift = 0.894**, p. ej. *Fargo* $\leftrightarrow$ *La Comunidad del Anillo*), útiles para **evitar** recomendaciones entre audiencias disjuntas.
  - Se demuestra cuantitativamente por qué Apriori por sí solo no basta en producción: baja cobertura del catálogo (*cold start*) y ausencia de orden secuencial real (el 59% de usuarios calificó todo su historial en una sola sesión).
  - El módulo refactorizado incorpora recomendación **por canasta/historial completo** (`recommend_from_basket`), aprovechando reglas compuestas ($2 \to 1$, $3 \to 1$) y filtrando películas ya vistas.

<p align="center">
  <img src="assets/figures/01_movies_rules_scatter.png" alt="Mapa Support vs Confidence coloreado por Lift" width="680"/>
</p>

---

### Caso 2 · Detección de Fraude en Tarjetas de Crédito con Ensambles y Stacking
- **Notebook:** [`notebooks/02_deteccion_fraude_ensambles_stacking.ipynb`](notebooks/02_deteccion_fraude_ensambles_stacking.ipynb) | **Módulo:** [`src/caso2_fraude_ensambles.py`](src/caso2_fraude_ensambles.py)
- **Diseño sin fuga de datos:** eliminación de 1,081 duplicados antes del *split* estratificado; `RandomUnderSampler` y `StandardScaler` encapsulados en `imblearn.pipeline.Pipeline` para que el balanceo ocurra exclusivamente dentro de cada fold de entrenamiento.
- **Comparación de arquitecturas:** `GridSearchCV` (5 folds estratificados) optimizando **AUPRC** sobre **Random Forest (Bagging)**, **Gradient Boosting** y **Stacking Heterogéneo** (`LogisticRegression + KNN + RandomForest`).
- **Mejoras de ingeniería en `src/`:**
  - `FraudFeatureTransformer` con transformación `log(1 + Amount)` y **codificación horaria cíclica** (`Hora_sin`, `Hora_cos`) para preservar la continuidad entre las `23:59` y `00:00`.
  - Calibración de umbral *out-of-fold* (`optimize_threshold_cv`) tanto por **máximo F1** como por **mínimo costo bancario esperado** ($C_{FN}\cdot FN + C_{FP}\cdot FP$), además de pipeline alternativo con `class_weight='balanced_subsample'` sobre el 100% del Train.

<p align="center">
  <img src="assets/figures/02_fraud_pr_curves.png" alt="Curvas Precisión-Recall en Test" width="560"/>
</p>

---

### Caso 3 · Estimación del Precio de Viviendas con Regularización ($L_2$, $L_1$, Elastic Net)
- **Notebook:** [`notebooks/03_precios_viviendas_regularizacion.ipynb`](notebooks/03_precios_viviendas_regularizacion.ipynb) | **Módulo:** [`src/caso3_precios_regularizacion.py`](src/caso3_precios_regularizacion.py)
- **Preprocesamiento de dominio:** imputación semántica de `NA` estructurales (`PoolQC`, `GarageType`, `BsmtQual` $\to$ `'None'`), codificación ordinal de escalas de calidad (`Ex`..`Po` $\to 5..0$), One-Hot para nominales y creación de 13 predictores de dominio (`TotalSF`, `TotalBath`, `OverallGrade`, antigüedad, etc.), expandiendo el espacio a **265 predictores**.
- **Regularización frente a multicolinealidad:** los tres modelos penalizados superan claramente a OLS sin regularizar ($R^2$: `0.900` $\to$ `0.927`; MAE: `\$15,378` $\to$ `\$13,750`). **Lasso** iguala la precisión predictiva de Elastic Net anulando **167 coeficientes redundantes**.
- **Mejoras de ingeniería en `src/`:**
  - `SkewnessLogTransformer(BaseEstimator, TransformerMixin)` integrado dentro del `Pipeline` para estimar la asimetría únicamente con el fold de entrenamiento activo (cero *data leakage*).
  - Imputación de `GarageYrBlt` con `YearBuilt` en ausencia de garaje (evitando saltos artificiales a `0` en modelos lineales) y cotas no negativas en variables temporales.

<p align="center">
  <img src="assets/figures/03_housing_coef_traces.png" alt="Traza de coeficientes Ridge vs Lasso" width="760"/>
</p>

---

## Estructura del Repositorio

```text
├── README.md                                  # Documentación general y resultados principales
├── requirements.txt                           # Dependencias para reproducir experimentos y tests
├── pyproject.toml                             # Configuración del paquete Python y herramientas de desarrollo
├── LICENSE                                    # Licencia MIT
├── assets/
│   └── figures/                               # Gráficas exportadas de los tres casos de estudio
├── data/
│   ├── README.md                              # Enlaces oficiales de Kaggle e instrucciones de descarga
│   ├── 01_movies/                             # ratings_small.csv, links_small.csv, movies_metadata.csv
│   ├── 02_fraud/                              # creditcard.csv
│   └── 03_housing/                            # train.csv
├── notebooks/
│   ├── 01_recomendacion_peliculas_apriori.ipynb
│   ├── 02_deteccion_fraude_ensambles_stacking.ipynb
│   └── 03_precios_viviendas_regularizacion.ipynb
├── src/
│   ├── __init__.py
│   ├── utils.py                               # Resolución automática de rutas y estilo visual Matplotlib
│   ├── caso1_recomendador_apriori.py          # Pipeline Apriori y recomendador por ítem / canasta
│   ├── caso2_fraude_ensambles.py              # Transformador cíclico, ensambles y optimización de umbral
│   └── caso3_precios_regularizacion.py        # Ingeniería Ames Housing sin leakage y regularización L1/L2
├── tests/
│   └── test_pipelines.py                      # Pruebas unitarias de transformadores y lógica de negocio
└── docs/
    ├── Indicaciones_del_trabajo.pdf           # Especificación original de los 3 casos
    ├── Resumen_Ejecutivo_Resultados.pdf       # Informe ejecutivo resumido
    └── linkedin_post.md                       # Textos breves sugeridos para publicar en LinkedIn
```

---

## Instalación y Uso Rápido

### 1. Clonar e instalar dependencias

```bash
git clone https://github.com/<tu-usuario>/<nombre-del-repo>.git
cd <nombre-del-repo>

python -m venv .venv
# En Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# En Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Descargar los datasets de Kaggle
Sigue las instrucciones de [`data/README.md`](data/README.md) para colocar los archivos `.csv` en `data/01_movies/`, `data/02_fraud/` y `data/03_housing/`.

### 3. Ejecutar pruebas unitarias y pipelines modulares

```bash
# Ejecutar suite de pruebas unitarias (no requiere descargar los CSV de Kaggle)
python -m unittest discover -s tests -v

# Ejecutar cada caso desde la línea de comandos
python -m src.caso1_recomendador_apriori
python -m src.caso2_fraude_ensambles
python -m src.caso3_precios_regularizacion
```

### 4. Explorar los Jupyter Notebooks

```bash
jupyter notebook notebooks/
```
