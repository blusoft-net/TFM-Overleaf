# TFM — Hotel Customer Segmentation with Activity Preference Inference

Master's Thesis (Trabajo Fin de Máster) by **Andrea Barbato** — June 2025.

The project segments hotel customers and infers their likely activity
preferences (culture, nightlife, gastronomy, outdoor) from booking behavior
and special requests, using unsupervised clustering on the public *Hotel
Lisboa* dataset.

---

## 1. Dataset

- **Source:** Antonio et al. (2020), *Hotel Booking Demand* — Kaggle
  (`HotelCustomersDataset.xlsx`, hotel in Lisbon).
- **Original size:** 83,590 rows.
- **After cleaning:** 63,551 rows (~24% removed).
- Cleaning rules implemented per §3.2 of the thesis: exclusion of
  cancellations, zero-night bookings, negative-revenue rows, and capping
  outliers at the 99th percentile (`LodgingRevenue`, `OtherRevenue`,
  `AverageLeadTime`).

---

## 2. Repository layout

```
tfm/
├── data/
│   ├── raw/                       # Original .xlsx (Kaggle, untouched)
│   └── processed/                 # Cleaned + engineered datasets (.csv) and metadata
├── notebook/                      # Four sequential Jupyter notebooks (01 → 04)
│   └── reports/                   # Local figures produced during exploration
├── models/                        # Persisted KMeans models (.pkl) + metadata (.json)
└── reports/
    ├── figs/                      # Final figures used in the thesis
    └── tables/                    # Final summary tables (segment profiles, recommendations)
```

---

## 3. Pipeline

The four notebooks in [notebook/](notebook/) must be run in order. Each
reads the output of the previous one.

| # | Notebook | Input | Output |
|---|----------|-------|--------|
| 01 | [01_data_loading_and_cleaning.ipynb](notebook/01_data_loading_and_cleaning.ipynb) | `data/raw/HotelCustomersDataset.xlsx` | `data/processed/hotel_cleaned.csv` + [cleaning_metadata.json](data/processed/cleaning_metadata.json) |
| 02 | [02_feature_engineering.ipynb](notebook/02_feature_engineering.ipynb) | `hotel_cleaned.csv` | `hotel_features.csv`, `hotel_features_scaled.csv` + [features_metadata.json](data/processed/features_metadata.json) |
| 03 | [03_clustering_and_segmentation.ipynb](notebook/03_clustering_and_segmentation.ipynb) | `hotel_features_scaled.csv` | `models/kmeans_model_k{4,5}.pkl`, `data/processed/cluster_labels_k{4,5}.csv`, [clustering_metadata_k5.json](models/clustering_metadata_k5.json) |
| 04 | [04_cluster_profiling_final.ipynb](notebook/04_cluster_profiling_final.ipynb) | cluster labels + cleaned data | tables and figures in [reports/](reports/) |

Random seed is fixed at `42` throughout.

---

## 4. Feature engineering (50 features in 8 blocks)

Defined in [features_metadata.json](data/processed/features_metadata.json):

| Block | # | Description |
|-------|---|-------------|
| RFM | 4 | Recency, frequency, monetary derivatives |
| Temporal | 4 | Lead time, length-of-stay buckets |
| Composition | 5 | Persons per room, couples / groups / children flags |
| Special_Requests | 13 | One-hot SR\* flags (high floor, quiet room, twin bed, etc.) |
| Channel | 4 | Distribution channel (Direct, Travel Agent, …) |
| Segment | 7 | Market segment one-hots |
| Region | 9 | Aggregated region of origin |
| Proxy_Scores | 4 | Activity preference proxies (see §5) |

### Activity proxy scores

Four weighted composite scores in `[0, 1]`, designed to act as a soft
inference of preferred activity from booking signals (see
[features_metadata.json](data/processed/features_metadata.json) for
exact weights):

- **CR — Culture / Relax**: quiet room, high floor, longer lead time, couple stay.
- **NS — Nightlife / Social**: short stay, last-minute booking, twin bed, group, no children.
- **GASTRO — Gastronomy**: high ADR, couple, king-size bed, medium length of stay.
- **OUT — Outdoor / Adventure**: children present, group, long stay, high persons/room.

Dominant-category distribution before clustering:
GASTRO 34,727 · NS 23,293 · CR 3,223 · OUT 2,308.

---

## 5. Clustering results

K-means is fit on a PCA reduction of the 50 scaled features
(30 components, ~91% variance retained). Both `k=4` and `k=5` are
trained and persisted; **k=5 is selected** based on stability.

| Metric | k=4 | k=5 |
|--------|-----|-----|
| Silhouette | 0.184 | 0.181 |
| Davies–Bouldin | 2.14 | 1.82 |
| Calinski–Harabasz | 4920.8 | 4862.4 |
| Stability (ARI) | 0.0002 | **0.934** ("alta") |

### Final segments (k=5) — see [segment_profiles_k5.csv](reports/tables/segment_profiles_k5.csv)

| Cluster | Clients | %    | Dominant | Top recommendations |
|---------|---------|------|----------|---------------------|
| 0 | 8,149 | 12.8% | GASTRO | NS · GASTRO · CR |
| 1 | 35,038 | 55.1% | GASTRO | GASTRO · NS · CR |
| 2 | 12,445 | 19.6% | GASTRO | NS · GASTRO · CR |
| 3 | 598 | 0.9% | CR | OUT · GASTRO · NS |
| 4 | 7,321 | 11.5% | NS | NS · OUT · GASTRO |

Per-cluster activity recommendations live in
[segment_recommendations_k5.csv](reports/tables/segment_recommendations_k5.csv);
channel and geography breakdowns in
[04_channels_by_cluster.csv](reports/tables/04_channels_by_cluster.csv) and
[04_geography_by_cluster.csv](reports/tables/04_geography_by_cluster.csv).

---

## 6. Reproducing

Dependencies are declared in [requirements.txt](requirements.txt) at the
repository root. Install once:

```bash
pip install -r requirements.txt
```

Then run the notebooks in order:

```bash
jupyter lab notebook/01_data_loading_and_cleaning.ipynb
# then 02, 03, 04
```

Outputs land in `data/processed/`, `models/`, and `reports/` (figures
and tables).

> Notebooks 02-04 still keep their original `%pip install` line at the top.
> They will be migrated to `requirements.txt` in their own cleanup pass.

---

## 7. Key figures

Final figures used in the thesis are in [reports/figs/](reports/figs/):

- [02_proxy_scores_distribution.png](reports/figs/02_proxy_scores_distribution.png) — distribution of the four proxy scores
- [03_kmeans_selection.png](reports/figs/03_kmeans_selection.png) — k selection (elbow / silhouette)
- [03_pca_variance.png](reports/figs/03_pca_variance.png) — explained-variance curve
- [03_distribution_k5.png](reports/figs/03_distribution_k5.png) — cluster size distribution
- [03_profiles_radar_k5.png](reports/figs/03_profiles_radar_k5.png) — radar plot of segment profiles
- [04_cluster_profiles_heatmap.png](reports/figs/04_cluster_profiles_heatmap.png), [04_special_requests_heatmap.png](reports/figs/04_special_requests_heatmap.png), [04_tsne_2d_clusters.png](reports/figs/04_tsne_2d_clusters.png) — final profiling visuals
