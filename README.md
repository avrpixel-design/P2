# Topological Disentanglement of Speech Manifolds

Reproducibility code for the INTERSPEECH 2026 submission.

## Overview

This framework validates the separability of emotional, linguistic, and pathological speech dimensions through complementary topological analyses:

- **Clustering quality** (Silhouette, Davies–Bouldin, Calinski–Harabasz)
- **Bootstrap stability** analysis with resampling-based robustness
- **Confound detection** (Parkinson's–accent overlap)
- **t-SNE manifold visualisation** with trustworthiness scoring
- **Shapley-style dataset attribution** for clustering metrics

## Repository Structure

```
├── README.md
├── requirements.txt
├── configs/
│   └── experiment_config.yaml   # All hyperparameters and seeds
├── src/
│   ├── run_experiment.py        # Full experiment pipeline (feature extraction → analysis)
│   ├── generate_results.py      # Generate all figures and tables from cached results
│   └── prepare_data.py          # Generate deterministic file lists for reproducibility
├── data/                        # Place datasets here
└── output/                      # Generated results
```

## Datasets

| Dimension     | Dataset 1             | Dataset 2                              |
|---------------|-----------------------|----------------------------------------|
| Emotional     | RAVDESS (1,440 utt.)  | IEMOCAP (10,039 utt.)                  |
| Linguistic    | L2-ARCTIC (26,867 utt.)| GMU Speech Accent Archive (2,140 spk.) |
| Pathological  | UA-Speech (dysarthric)| MDVR-KCL (Parkinson's)                 |

### Download Sources

| Dataset   | Source | Access |
|-----------|--------|--------|
| RAVDESS   | [Zenodo](https://zenodo.org/record/1188976) | Open |
| IEMOCAP   | [USC](https://sail.usc.edu/iemocap/) | Request required |
| L2-ARCTIC | [Psi Lab](https://psi.engr.tamu.edu/l2-arctic-corpus/) | Open |
| GMU       | [accent.gmu.edu](https://accent.gmu.edu/) | Open |
| UA-Speech | [UIC](http://www.isle.illinois.edu/sst/data/UASpeech/) | Request required |
| MDVR-KCL  | [Zenodo](https://zenodo.org/record/2867216) | Open |

Place downloaded datasets in `data/` following the structure below, then run data preparation:

```bash
data/
├── RAVDESS/           # Unzip all Actor_* folders here
├── IEMOCAP/           # Session folders (Session1-5)
├── L2-ARCTIC/         # Speaker folders (ABA, BWC, ...)
├── GMU/               # Individual speaker recordings
├── UA-Speech/         # Speaker folders (M01, F01, ...)
└── MDVR-KCL/          # Participant recordings
```

### Data Preparation

After downloading, generate deterministic file lists:

```bash
# On the original machine (locks glob ordering that produced paper results)
python src/prepare_data.py --data-dir data --max-samples 500

# On a new machine (seeded shuffle for cross-platform determinism)
python src/prepare_data.py --data-dir data --max-samples 500 --mode shuffle --seed 42
```

Pre-generated file lists from the original system are included in `data/file_lists/`.

> **Note on reproducibility:** Using `--mode shuffle` on a new machine will select a different 500-sample subset; results will be numerically close but not identical. For exact reproduction of published tables and figures, use `generate_results.py` with the cached results (shipped in `output/`).

## Feature Sets

| Set              | Dim | Components                                        |
|------------------|-----|---------------------------------------------------|
| Source **s**     | 9   | F0 stats (6), jitter, shimmer, HNR                |
| Filter **f**     | 32  | F1–F3, B1–B3 (6), MFCCs + delta (26)              |
| Emotional **e**  | 28  | Source (9), energy (3), spectral (3), padding      |
| Linguistic **l** | 33  | Formants (6), MFCCs + Δ² (25), temporal (2)        |
| Pathological **p**| 16 | Voice quality (3), formants (6), F2 velocity (1)   |

## Installation

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Requires Python ≥ 3.8. GPU recommended.

## Usage

### Full experiment

```bash
python src/run_experiment.py \
    --ravdess data/RAVDESS \
    --iemocap data/IEMOCAP \
    --l2arctic data/L2-ARCTIC \
    --gmu "data/GMU-Accented Speech Archive" \
    --uaspeech data/UA-Speech \
    --mdvr data/MDVR-KCL \
    --output-dir output \
    --max-samples 500
```

### Generate figures and tables from cache

```bash
python src/generate_results.py --cache-dir output --output-dir output
```

### Current `generate_res.py` output selection

The current `src/generate_res.py` configuration is intentionally narrowed to:

- Figures: **Fig 2.2** (`P2_fig2_2_tsne_single_contour`) and **Fig 4** (`P2_fig4_confound`)
- Tables: **Table 2** (`P2_table2_clustering`) and **Table 3** (`P2_table3_trustworthiness`)

Other figure/table generation calls remain in the file but are commented out for quick re-enable.

**Relevant outputs:**

| Output | File |
|--------|------|
| Clustering metrics | `P2_clustering_metrics.pdf` |
| Clustering radar | `P2_clustering_metrics_radar.pdf` |
| Bootstrap stability | `P2_bootstrap_stability.pdf` |
| Confound analysis | `P2_confound_analysis.pdf` |
| Shapley attribution heatmap | `P2_shapley_attribution_heatmap.pdf` |
| Shapley attribution bars | `P2_shapley_attribution_bars.pdf` |
| t-SNE comparison | `P2_fig_tsne_comparison.pdf` |
| Manifold quality | `P2_fig_manifold_quality.pdf` |
| Clustering by dimension (table) | `P2_table_clustering_metrics_by_dimension.csv` / `.tex` |
| Clustering summary (table) | `P2_table_clustering_metrics_summary.csv` / `.tex` |
| Clustering ranks (table) | `P2_table_clustering_rank.csv` / `.tex` |
| Confound summary (table) | `P2_table_confound_summary.csv` / `.tex` |
| t-SNE setup (table) | `P2_table_tsne_comparison.csv` / `.tex` |
| Manifold quality (table) | `P2_table_manifold_quality.csv` / `.tex` |

## Reproducibility

### Seeds

| Parameter       | Value                    |
|-----------------|--------------------------|
| Global seed     | 42                       |
| Bootstrap seeds | 42 + b (b = 0…9)        |
| t-SNE seed      | 42                       |

### Key Hyperparameters

All parameters in `configs/experiment_config.yaml`. Key values:

| Parameter              | Value   |
|------------------------|---------|
| Samples/dataset        | 500     |
| Bootstrap resamples    | 10      |
| KMeans clusters (k)    | 3       |
| t-SNE perplexity       | 30      |
| t-SNE iterations       | 1000    |
| Silhouette metric      | euclidean |
| PCA pre-reduction dim  | 50 (for t-SNE) |

## License

Code provided for research reproducibility. See individual dataset licenses for data terms.
