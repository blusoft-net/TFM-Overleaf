# TFM — Segmentación de clientes hoteleros con inferencia de preferencias de actividad

Trabajo Fin de Máster de **Andrea Barbato** (ETSII, Universidad de Sevilla, convocatoria de julio, curso 2025/26): *Métodos de aprendizaje automático para la recomendación de actividades en la industria hostelera*. Dirigido por David Orellana Martín y Luis Valencia Cabrera.

El proyecto segmenta 63.551 clientes de un hotel urbano de Lisboa mediante *clustering* no supervisado (K-means, $k=5$) e infiere sus preferencias de actividad (cultura y relax, ocio nocturno y social, gastronomía, aire libre) a partir del comportamiento de reserva y las solicitudes especiales, sin encuestas.

---

## 1. Dataset

- **Fuente:** Antonio, N. (2020), *A hotel's customers dataset*, [Kaggle](https://www.kaggle.com/datasets/nantonio/a-hotels-customers-dataset) (`HotelCustomersDataset.xlsx`, hotel urbano de Lisboa, 2015-2018). Descrito en Antonio, de Almeida y Nunes (2020), *Data in Brief* 33:106583 ([doi:10.1016/j.dib.2020.106583](https://doi.org/10.1016/j.dib.2020.106583)), publicado bajo licencia **CC BY 4.0**, que permite su redistribución con atribución; el fichero original se incluye sin modificar en `data/raw/`.
- No debe confundirse con *Hotel booking demand datasets* (2019), del mismo autor: son recursos distintos (aquel es a nivel de reserva y de dos hoteles; este, agregado por cliente y de un único hotel).
- **Tamaño original:** 83.590 filas (clientes).
- **Tras la limpieza:** 63.551 filas (24,0 % eliminado).
- Reglas de limpieza según §3.2 de la memoria: exclusión de cancelaciones, reservas de cero noches e ingresos negativos, y recorte de valores extremos al percentil 99 (`LodgingRevenue`, `OtherRevenue`, `AverageLeadTime`).

---

## 2. Estructura del repositorio

```
tfm/
├── data/
│   ├── raw/                       # .xlsx original de Kaggle, sin tocar
│   └── processed/                 # Datasets limpios y con features (.csv) + metadatos (.json)
├── notebook/                      # Seis notebooks secuenciales de Jupyter (01 → 04, con 02b y 03b)
├── models/                        # Modelos KMeans persistidos (.pkl) + metadatos (.json)
├── reports/
│   ├── figs/                      # Figuras finales usadas en la memoria
│   └── tables/                    # Tablas resumen (perfiles de segmento, recomendaciones, sensibilidad)
├── overleaf/                      # Fuente LaTeX de la memoria (compilada en Overleaf)
└── requirements.txt               # Dependencias de Python
```

---

## 3. Pipeline

Los notebooks de [notebook/](notebook/) se ejecutan en orden; cada uno lee la salida del anterior. Los notebooks `02b` y `03b` son análisis de validación: no alteran el flujo principal ni sus salidas.

| # | Notebook | Papel | Salida principal |
|---|----------|-------|------------------|
| 01 | [01_data_loading_and_cleaning.ipynb](notebook/01_data_loading_and_cleaning.ipynb) | Limpieza del .xlsx original | `hotel_cleaned.csv` + [cleaning_metadata.json](data/processed/cleaning_metadata.json) |
| 02 | [02_feature_engineering.ipynb](notebook/02_feature_engineering.ipynb) | Construcción de las 47 *features* (incluidos los 4 *scores proxy*) | `hotel_features.csv`, `hotel_features_scaled.csv` + [features_metadata.json](data/processed/features_metadata.json) |
| 02b | [02b_proxy_weight_sensitivity.ipynb](notebook/02b_proxy_weight_sensitivity.ipynb) | Análisis de sensibilidad de los 23 pesos del sistema *proxy* (validación) | Tablas `02b_*.csv` y figuras `02b_*.png` en [reports/](reports/) |
| 03 | [03_clustering_and_segmentation.ipynb](notebook/03_clustering_and_segmentation.ipynb) | PCA(30) + K-means ($k \in [3,8]$, selección de $k=5$), estabilidad *bootstrap* | `models/kmeans_model_k{4,5}.pkl`, `cluster_labels_k{4,5}.csv`, [clustering_metadata_k5.json](models/clustering_metadata_k5.json) |
| 03b | [03b_pca_justification.ipynb](notebook/03b_pca_justification.ipynb) | Justificación del número de componentes PCA (scree, Kaiser, *broken-stick*, robustez ARI) | Tablas `03b_*.csv` y figuras `03b_*.png` en [reports/](reports/) |
| 04 | [04_cluster_profiling_final.ipynb](notebook/04_cluster_profiling_final.ipynb) | Perfilado de los segmentos | Tablas y figuras finales en [reports/](reports/) |

La semilla aleatoria está fijada en `42` en todo el flujo.

---

## 4. Ingeniería de características (47 features en 8 bloques)

Registradas en [features_metadata.json](data/processed/features_metadata.json):

| Bloque | # | Descripción |
|--------|---|-------------|
| RFM | 3 | Recencia, frecuencia y valor monetario |
| Temporal | 2 | Antelación de reserva y duración de estancia |
| Composition | 5 | Ocupación por habitación e indicadores de solo/pareja/grupo/niños |
| Special_Requests | 13 | Indicadores SR\* (planta alta, habitación tranquila, camas separadas, cuna...) |
| Channel | 4 | Canal de distribución (directo, agencia...) |
| Segment | 7 | Segmento de mercado (*one-hot*) |
| Region | 9 | Región de procedencia agregada |
| Proxy_Scores | 4 | *Scores proxy* de actividad (véase abajo) |

### Scores proxy de actividad

Cuatro índices compuestos ponderados en `[0, 1]`, diseñados como inferencia indirecta de la actividad preferida a partir de señales de reserva (pesos exactos en [features_metadata.json](data/processed/features_metadata.json) y procedencia de cada peso en [02b_weight_provenance.csv](reports/tables/02b_weight_provenance.csv)):

- **CR — Cultura y relax**: habitación tranquila, planta alta, reserva planificada, pareja.
- **NS — Ocio nocturno y social**: estancia corta, reserva de última hora, camas separadas, grupo, sin niños.
- **GASTRO — Gastronomía**: ADR alto, pareja, cama king, estancia media.
- **OUT — Aire libre**: niños, grupo, estancia larga, alta ocupación por habitación.

Distribución de la categoría dominante antes del *clustering*: GASTRO 34.727 · NS 23.293 · CR 3.223 · OUT 2.308.

---

## 5. Resultados del clustering

K-means se ajusta sobre una reducción PCA de las 47 *features* estandarizadas (30 componentes, 91,1 % de varianza retenida). Se entrenan y persisten $k=4$ y $k=5$; **se selecciona $k=5$** por el mejor Davies-Bouldin y la mayor granularidad interpretativa (aísla el segmento de familias), con estabilidad verificada por *bootstrap*.

| Métrica | k=4 | k=5 |
|---------|-----|-----|
| Silhouette | 0,184 | 0,181 |
| Davies-Bouldin | 2,14 | **1,82** |
| Calinski-Harabasz | 4.920,8 | 4.862,4 |
| Mediana ARI (bootstrap, 50 iter.) | 0,999 | 0,998 |

### Segmentos finales (k=5) — véase [segment_profiles_k5.csv](reports/tables/segment_profiles_k5.csv)

| Cluster | Etiqueta | Clientes | % | Actividad dominante | Top 3 recomendaciones |
|---------|----------|----------|-----|---------------------|-----------------------|
| 0 | Direct Bookers | 8.149 | 12,8 % | NS | NS · GASTRO · CR |
| 1 | Romantic Couples | 35.038 | 55,1 % | GASTRO | GASTRO · NS · CR |
| 2 | Solo Travelers | 12.445 | 19,6 % | NS | NS · GASTRO · CR |
| 3 | Families with Kids | 598 | 0,9 % | OUT | OUT · GASTRO · NS |
| 4 | Large Groups | 7.321 | 11,5 % | NS | NS · OUT · GASTRO |

Las recomendaciones por segmento están en [segment_recommendations_k5.csv](reports/tables/segment_recommendations_k5.csv); los desgloses por canal y procedencia, en [04_channels_by_cluster.csv](reports/tables/04_channels_by_cluster.csv) y [04_geography_by_cluster.csv](reports/tables/04_geography_by_cluster.csv).

---

## 6. Reproducción

Las dependencias están declaradas en [requirements.txt](requirements.txt):

```bash
pip install -r requirements.txt
```

Después, ejecutar los notebooks en orden:

```bash
jupyter lab notebook/01_data_loading_and_cleaning.ipynb
# después 02, 02b, 03, 03b, 04
```

Las salidas se generan en `data/processed/`, `models/` y `reports/`.

> Algunos notebooks conservan una línea `%pip install` en su primera celda por comodidad;
> la referencia canónica de dependencias es `requirements.txt`.

---

## 7. Figuras clave

Las figuras finales usadas en la memoria están en [reports/figs/](reports/figs/), entre ellas:

- [02_proxy_scores_distribution.png](reports/figs/02_proxy_scores_distribution.png) — distribución de los cuatro *scores proxy*
- [02b_weight_sensitivity_tornado.png](reports/figs/02b_weight_sensitivity_tornado.png) — sensibilidad de la partición a cada peso
- [03_pre_clustering_projection.png](reports/figs/03_pre_clustering_projection.png) — proyección PCA/UMAP previa al *clustering*
- [03_kmeans_selection.png](reports/figs/03_kmeans_selection.png) — selección de $k$ (codo, Silhouette, Davies-Bouldin, Calinski-Harabasz)
- [03b_pca_scree.png](reports/figs/03b_pca_scree.png) — justificación del número de componentes
- [03_distribution_k5.png](reports/figs/03_distribution_k5.png) — distribución de tamaños por segmento
- [03_profiles_radar_k5.png](reports/figs/03_profiles_radar_k5.png) — radar de perfiles de actividad
- [03_clusters_k5_projection.png](reports/figs/03_clusters_k5_projection.png) — proyección PCA/UMAP coloreada por segmento
- [04_cluster_profiles_heatmap.png](reports/figs/04_cluster_profiles_heatmap.png), [04_special_requests_heatmap.png](reports/figs/04_special_requests_heatmap.png) — perfilado final

---

## 8. Memoria

El directorio [overleaf/](overleaf/) contiene el fuente LaTeX completo de la memoria del TFM, sincronizado con Overleaf para su compilación.
